"""Find unseen Lichess players, save eligible PGNs and prepare a multi-player manifest.
Place in chessai/ next to personalize_pgn.py. Run from the project root.
Uses public rated rapid game exports, sequential requests, and resumable state.
"""
from __future__ import annotations

import argparse
from collections import Counter
import http.client
import json
from pathlib import Path
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request

import chess.pgn

from .common import load_checkpoint, read_metadata
from .prepare import open_pgn, valid_game, game_timestamp
from .personalize_pgn import BUDGETS, digest, game_id, scan_population, save_player, write_json
from .fetch_lichess import parse_games


def names(headers):
    return {headers.get(k, '').strip().casefold() for k in ('White', 'Black')} - {''}


def header_eligible(h, filters):
    try:
        ratings = [int(h[k]) for k in ('WhiteElo', 'BlackElo')]
    except (ValueError, KeyError):
        return False
    event = h.get('Event', '').lower()
    return ('rated' in event and 'rapid' in event
            and h.get('Variant', 'Standard').lower() in ('standard', 'chess')
            and all(filters['elo_min'] <= x <= filters['elo_max'] for x in ratings)
            and h.get('SetUp') != '1' and not h.get('FEN')
            and all(h.get(k, '').upper() != 'BOT' for k in ('WhiteTitle', 'BlackTitle')))


def fetch(user, count):
    params = urllib.parse.urlencode({'max': count, 'perfType': 'rapid', 'rated': 'true',
        'clocks': 'true', 'evals': 'false', 'opening': 'false', 'moves': 'true', 'sort': 'dateDesc'})
    url = 'https://lichess.org/api/games/user/' + urllib.parse.quote(user, safe='') + '?' + params
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={'Accept': 'application/x-chess-pgn',
                'User-Agent': 'HumanAlignedChessAI public game research'})
            with urllib.request.urlopen(req, timeout=120) as response:
                text = response.read().decode('utf-8-sig')
            if text.strip() and not text.lstrip().startswith('['):
                raise RuntimeError('Unexpected response format from Lichess')
            time.sleep(1.2)
            return text
        except urllib.error.HTTPError as exc:
            if exc.code in (403, 404):
                print(f'  HTTP {exc.code}: unavailable account', flush=True)
                time.sleep(1.2)
                return ''
            if exc.code != 429 and not 500 <= exc.code < 600:
                raise
            try:
                retry = int(exc.headers.get('Retry-After', '0'))
            except (ValueError, TypeError):
                retry = 0
            delay = max(retry, 65 if exc.code == 429 else 5 * (attempt + 1))
            print(f'  HTTP {exc.code}; waiting {delay}s', flush=True)
            time.sleep(delay)
        except (TimeoutError, OSError, http.client.HTTPException, UnicodeError) as exc:
            print(f'  Interrupted request: {exc}', flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError('Repeated API/network errors. Stop and resume later with the same command.')


def eligible(text, user, filters, forbidden_ids):
    games, opponents, seen = [], Counter(), set()
    scanned = 0
    for game in parse_games(text):
        scanned += 1
        players = names(game.headers)
        gid = game_id(game.headers)
        if user not in players or not gid or gid in seen:
            continue
        if not valid_game(game, filters['elo_min'], filters['elo_max'], filters['min_plies'], set()):
            continue
        seen.add(gid)
        opponents.update(players - {user})
        if gid not in forbidden_ids:
            games.append((game_timestamp(game), gid, game))
    games.sort(key=lambda x: (x[0], x[1]))
    return games, opponents, scanned


def save_pgn(path, games):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.pgn.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        for _, _, game in games:
            f.write(game.accept(chess.pgn.StringExporter(headers=True, variations=False, comments=True)) + '\n\n')
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', default='data/processed_50k')
    p.add_argument('--checkpoint', default='runs/population_50k_8blocks.pt')
    p.add_argument('--population-pgn', default='')
    p.add_argument('--first-pgn', default='data/eenneess.pgn')
    p.add_argument('--first-player', default='eenneess')
    p.add_argument('--out', default='runs/personalization_auto')
    p.add_argument('--pgn-out', default='data/auto_players')
    p.add_argument('--num-players', type=int, default=9, help='Additional players, excluding first-player')
    p.add_argument('--min-games', type=int, default=200)
    p.add_argument('--fetch-games', type=int, default=1500, help='Max recent rated rapid games per candidate')
    p.add_argument('--max-candidates', type=int, default=60, help='New candidate requests per invocation')
    p.add_argument('--max-seeds', type=int, default=10, help='Fallback population seed requests per invocation')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if args.min_games < 200 or args.fetch_games < args.min_games or min(args.num_players, args.max_candidates) < 1 or args.max_seeds < 0:
        p.error('Require min-games >= 200, fetch-games >= min-games, positive player/candidate counts and nonnegative max-seeds')
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    pgn_root = Path(args.pgn_out)
    meta = read_metadata(args.data)
    model, ck = load_checkpoint(args.checkpoint, 'cpu')
    if ck['metadata'] != meta or meta.get('target_player'):
        raise ValueError('Expected matching original population dataset and checkpoint')
    del model, ck
    fingerprint = digest(args.checkpoint)
    source = Path(args.population_pgn or meta['data_source'])
    first_path = Path(args.first_pgn)
    if source.resolve() == first_path.resolve():
        raise ValueError('First player PGN must differ from population PGN')
    first = args.first_player.strip().casefold()
    filters = meta['filters']
    print(f'Scanning population: {source}', flush=True)
    forbidden_names, forbidden_ids = scan_population(source)
    vocab = set(meta['player_vocab'])
    if not vocab.issubset(forbidden_names):
        raise ValueError('Original PGN does not contain all training players')
    if first in forbidden_names or first in vocab:
        raise ValueError('First player is not unseen')
    forbidden_names |= vocab | {first}
    print(f'Scanning first player: {first_path}', flush=True)
    first_candidates = Counter()
    first_count = 0
    with open_pgn(first_path) as f:
        while (h := chess.pgn.read_headers(f)) is not None:
            players = names(h)
            if first not in players:
                continue
            first_count += 1
            gid = game_id(h)
            if gid:
                forbidden_ids.add(gid)  # conservatively exclude ALL first-player games
            if header_eligible(h, filters):
                first_candidates.update(players - forbidden_names)
    if not first_count:
        raise ValueError('First player was not found in --first-pgn')
    settings = {'first_player': first, 'first_pgn_sha256': digest(first_path),
                'population_pgn_sha256': digest(source), 'min_games': args.min_games,
                'fetch_games': args.fetch_games, 'seed': args.seed,
                'pgn_out': str(pgn_root.resolve())}
    manifest_path = root / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if (manifest.get('checkpoint_sha256') != fingerprint or manifest.get('filters') != filters
                or manifest.get('search_settings') != settings):
            raise ValueError('Search settings/data changed; use original settings or a fresh --out')
    else:
        manifest = {'checkpoint_sha256': fingerprint, 'filters': filters,
                    'players': [], 'budgets': list(BUDGETS), 'search_settings': settings,
                    'candidate_scores': dict(first_candidates), 'attempted': {}, 'used_seeds': [],
                    'selection': 'opponent discovery; availability-selected unseen public Lichess accounts; no shared game IDs'}
    scores = Counter(manifest['candidate_scores'])
    attempted = manifest['attempted']
    accepted = {x['player'] for x in manifest['players']}
    for info in manifest['players']:
        forbidden_ids.update(info['game_sites'])
        if not (root / info['folder'] / 'target_metadata.json').is_file():
            raise FileNotFoundError(f'Missing prepared folder: {info["folder"]}')
    seeds = sorted(vocab - {''})
    random.Random(args.seed).shuffle(seeds)
    used_seeds = set(manifest['used_seeds'])

    def persist():
        manifest['candidate_scores'] = dict(scores)
        manifest['used_seeds'] = sorted(used_seeds)
        write_json(manifest_path, manifest)

    def candidates():
        return sorted((u for u in scores if u not in forbidden_names and u not in attempted
                       and u not in accepted and re.fullmatch(r'[a-z0-9_-]{2,30}', u)),
                      key=lambda u: (-scores[u], u))

    persist()
    print(f'Already accepted: {len(accepted)}/{args.num_players}; candidates available: {len(candidates())}', flush=True)
    attempts = seed_requests = 0
    while len(accepted) < args.num_players and attempts < args.max_candidates:
        pool = candidates()
        if not pool:
            seed_user = next((s for s in seeds if s not in used_seeds), None)
            if seed_user is None or seed_requests >= args.max_seeds:
                break
            print(f'Expanding discovery from population seed: {seed_user}', flush=True)
            text = fetch(seed_user, min(300, args.fetch_games))
            _, opponents, _ = eligible(text, seed_user, filters, forbidden_ids)
            scores.update({u: n for u, n in opponents.items() if u not in forbidden_names})
            used_seeds.add(seed_user)
            seed_requests += 1
            persist()
            continue
        user = pool[0]
        attempts += 1
        print(f'Candidate {attempts}/{args.max_candidates}: {user} | accepted {len(accepted)}/{args.num_players}', flush=True)
        text = fetch(user, args.fetch_games)
        games, opponents, scanned = eligible(text, user, filters, forbidden_ids)
        scores.update({u: n for u, n in opponents.items() if u not in forbidden_names})
        print(f'  Scanned {scanned}; eligible non-overlapping {len(games)}', flush=True)
        if len(games) >= args.min_games:
            path = pgn_root / f'{user}.pgn'
            save_pgn(path, games)
            info = save_player(root, user, games, len(manifest['players']) + 1)
            info['pgn_path'] = str(path)
            info['pgn_sha256'] = digest(path)
            manifest['players'].append(info)
            accepted.add(user)
            forbidden_ids.update(info['game_sites'])
            print(f'  ACCEPTED {len(accepted)}/{args.num_players}: {user} | {len(games)} games | {path}', flush=True)
        else:
            print('  Rejected: insufficient eligible games in fetched sample', flush=True)
        attempted[user] = {'scanned': scanned, 'eligible': len(games), 'accepted': user in accepted}
        persist()
    print(f'\nPrepared {len(accepted)}/{args.num_players} additional players.', flush=True)
    for info in manifest['players']:
        print(f'  {info["player"]}: {sum(info["games"].values())} games', flush=True)
    if len(accepted) < args.num_players:
        print('Target not reached. Rerun same command to continue with untried candidates.', flush=True)
    else:
        print(f'Ready: python -m chessai.personalize_pgn --stage run --out "{root}" --data "{args.data}" --checkpoint "{args.checkpoint}"', flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nStopped. Completed candidates are saved; rerun the same command to resume.', flush=True)
        raise SystemExit(130)
