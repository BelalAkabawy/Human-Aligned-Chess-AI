"""Collect a small, deduplicated sample of rated rapid PGNs via Lichess public API.

Requires a public seed username. Expands to opponents found in eligible games.
Does not download the monthly Lichess database. Resumable via saved PGN + IDs.
"""
import argparse
import collections
import io
import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import chess.pgn
from .prepare import valid_game

BASE = 'https://lichess.org/api/games/user/'


def get_games(user, count, retries=5):
    params = urllib.parse.urlencode({
        'max': count, 'perfType': 'rapid', 'rated': 'true',
        'clocks': 'true', 'evals': 'false', 'opening': 'false',
        'moves': 'true', 'sort': 'dateDesc',
    })
    url = BASE + urllib.parse.quote(user, safe='') + '?' + params
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={
                'Accept': 'application/x-chess-pgn',
                'User-Agent': 'HumanAlignedChessAI research collector (public Lichess API)',
            })
            with urllib.request.urlopen(req, timeout=120) as response:
                return response.read().decode('utf-8', errors='replace')
        except urllib.error.HTTPError as e:
            if e.code in (404, 403):
                print(f'Skipping {user}: HTTP {e.code}', flush=True)
                return ''
            if e.code == 429 or 500 <= e.code < 600:
                delay = max(65 if e.code == 429 else 5 * (attempt + 1),
                            int(e.headers.get('Retry-After', '0') or 0))
                print(f'HTTP {e.code} for {user}; waiting {delay}s', flush=True)
                time.sleep(delay)
                continue
            raise
        except (TimeoutError, urllib.error.URLError) as e:
            print(f'Network issue for {user}: {e}; retrying', flush=True)
            time.sleep(5 * (attempt + 1))
    return ''


def parse_games(text):
    stream = io.StringIO(text)
    while True:
        game = chess.pgn.read_game(stream)
        if game is None:
            break
        yield game


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', default='Ixer83', help='Public Lichess username to start opponent discovery')
    p.add_argument('--games', type=int, default=5000)
    p.add_argument('--per-user', type=int, default=200)
    p.add_argument('--max-users', type=int, default=500)
    p.add_argument('--out', default='data/lichess_rapid_5k.pgn')
    p.add_argument('--min-elo', type=int, default=1600)
    p.add_argument('--max-elo', type=int, default=2000)
    p.add_argument('--min-plies', type=int, default=10)
    args = p.parse_args()
    if args.games < 1 or args.per_user < 1:
        p.error('games and per-user must be positive')
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    state_file = output.with_suffix(output.suffix + '.state.json')
    seen_ids = set()
    visited = set()
    queue = collections.deque([args.seed.casefold()])
    if state_file.exists():
        state = json.loads(state_file.read_text(encoding='utf-8'))
        seen_ids = set(state.get('seen_ids', []))
        visited = set(state.get('visited', []))
        queue = collections.deque(state.get('queue', []))
        if not queue:
            queue.append(args.seed.casefold())
        print(f'Resuming {len(seen_ids)} saved games', flush=True)
    elif output.exists() and output.stat().st_size:
        raise SystemExit('Existing PGN has no state file; choose a new --out path to avoid duplicates.')
    excluded = set()
    while len(seen_ids) < args.games and len(visited) < args.max_users and queue:
        user = queue.popleft()
        if user in visited:
            continue
        visited.add(user)
        data = get_games(user, args.per_user)
        accepted = 0
        discovered = set()
        with output.open('a', encoding='utf-8') as f:
            for game in parse_games(data):
                gid = game.headers.get('Site', '').rstrip('/').split('/')[-1]
                if not gid or gid in seen_ids:
                    continue
                if not valid_game(game, args.min_elo, args.max_elo, args.min_plies, excluded):
                    continue
                exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=True)
                f.write(game.accept(exporter) + '\n\n')
                seen_ids.add(gid)
                accepted += 1
                for name in (game.headers.get('White', ''), game.headers.get('Black', '')):
                    if name and name.casefold() not in visited:
                        discovered.add(name.casefold())
                if len(seen_ids) >= args.games:
                    break
        for name in sorted(discovered):
            if name not in queue:
                queue.append(name)
        state_file.write_text(json.dumps({'seen_ids': sorted(seen_ids),
                                          'visited': sorted(visited), 'queue': list(queue)}), encoding='utf-8')
        print(f'Users {len(visited)} | +{accepted} games from {user} | total {len(seen_ids)}/{args.games}', flush=True)
        time.sleep(1.2)
    print(f'Finished with {len(seen_ids)} eligible unique games at {output}', flush=True)
    if len(seen_ids) < args.games:
        print('Target not reached; try increasing --per-user or --max-users, or use another seed.', flush=True)


if __name__ == '__main__':
    main()
