"""Personalize a frozen chess model using a user-supplied local Lichess PGN.
No network calls. Run as python -m chessai.personalize_pgn.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import chess.pgn
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from .common import load_checkpoint, read_metadata, seed_everything, select_device, batch_to_device
from .dataset import DecisionDataset, RECORD_DTYPE, collate
from .engine import Score
from .prepare import open_pgn, valid_game, game_timestamp, game_decisions

BUDGETS = (0, 10, 20, 50, 100)
SPLITS = ('target_adapt', 'target_val', 'target_test')


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def game_id(headers):
    site = headers.get('Site', '').rstrip('/')
    if site.startswith(('https://lichess.org/', 'http://lichess.org/')):
        token = site.split('/')[-1].split('?')[0]
        return token[:8] if len(token) in (8, 12) and token.isalnum() else ''
    return ''


def scan_population(path):
    names, ids = set(), set()
    with open_pgn(path) as f:
        while (headers := chess.pgn.read_headers(f)) is not None:
            names.update(headers.get(k, '').casefold() for k in ('White', 'Black'))
            gid = game_id(headers)
            if gid:
                ids.add(gid)
    names.discard('')
    return names, ids


def save_player(root, user, games, slot):
    n = len(games)
    a, b = int(n * .7), int(n * .8)
    if not (a >= 1 and b > a and n > b):
        raise ValueError("Not enough games for all three chronological splits")
    folder = root / f'player_{slot:02d}'
    folder.mkdir(parents=True, exist_ok=True)
    order, counts, dates = {}, {}, {}
    for split, lo, hi in zip(SPLITS, (0, a, b), (a, b, n)):
        order[split] = list(range(lo, hi))
        counts[split] = 0
        dates[split] = [games[lo][0], games[hi-1][0]]
        with (folder / f'{split}.bin').open('wb') as f:
            for i in range(lo, hi):
                rec = game_decisions(games[i][2], i, split, {}, user)
                if not len(rec) or np.any(rec['player'] != 0):
                    raise ValueError('Unexpected target record')
                rec.tofile(f)
                counts[split] += len(rec)
    info = {'player': user, 'folder': folder.name, 'games': {k: len(v) for k, v in order.items()},
            'decisions': counts, 'game_order': order, 'dates': dates,
            'game_sites': [g[1] for g in games]}
    write_json(folder / 'target_metadata.json', info)
    return info


def prepare(args, root, meta, fingerprint):
    if not args.pgn or not args.player:
        raise ValueError('prepare requires --pgn and --player')
    manifest_path = root / 'manifest.json'
    if manifest_path.exists():
        raise FileExistsError('Output already prepared; use --stage run or a fresh --out directory')
    source = Path(args.population_pgn or meta['data_source'])
    target_path = Path(args.pgn)
    if source.resolve() == target_path.resolve():
        raise ValueError('Target and population PGNs must be different files')
    print(f'Scanning original PGN: {source}', flush=True)
    forbidden_names, forbidden_ids = scan_population(source)
    vocab = set(meta['player_vocab'])
    if not vocab.issubset(forbidden_names):
        raise ValueError('Original PGN must contain every training player; check --population-pgn')
    player = args.player.strip().casefold()
    if player in forbidden_names or player in vocab:
        raise ValueError('Player is already present in the original PGN; choose an unseen player')
    print(f'Reading local target PGN: {target_path}', flush=True)
    filters = meta['filters']
    games, seen = [], set(forbidden_ids)
    stats = dict(scanned=0, other_player=0, missing_id=0, duplicate_or_overlap=0, failed_filters=0)
    with open_pgn(target_path) as stream:
        while (g := chess.pgn.read_game(stream)) is not None:
            stats['scanned'] += 1
            h = g.headers
            if player not in (h.get('White','').casefold(), h.get('Black','').casefold()):
                stats['other_player'] += 1
                continue
            gid = game_id(h)
            if not gid:
                stats['missing_id'] += 1
                continue
            if gid in seen:
                stats['duplicate_or_overlap'] += 1
                continue
            if not valid_game(g, filters['elo_min'], filters['elo_max'], filters['min_plies'], set()):
                stats['failed_filters'] += 1
                continue
            games.append((game_timestamp(g), gid, g))
            seen.add(gid)
    games.sort(key=lambda x: (x[0], x[1]))
    n = len(games)
    print(json.dumps({**stats, 'eligible_games': n, 'filters': filters}, indent=2), flush=True)
    if n < 15:
        raise ValueError('Need at least 15 eligible games for a 10-game pilot with validation and test')
    available = int(n * .7)
    budgets = [b for b in BUDGETS if b <= available]
    info = save_player(root, player, games, 1)
    manifest = {'checkpoint_sha256': fingerprint, 'filters': filters, 'players': [info],
                'budgets': budgets, 'target_pgn_sha256': digest(target_path),
                'population_pgn_sha256': digest(source), 'filter_counts': stats,
                'selection': 'user supplied local PGN, strict unseen player'}
    write_json(manifest_path, manifest)
    print(json.dumps({'games': info['games'], 'decisions': info['decisions'],
                      'dates': info['dates'], 'budgets': budgets}, indent=2), flush=True)
    print('Ready: run --stage run with the same --out and checkpoint.', flush=True)


def loader(ds, batch_size, device, shuffle=False, seed=42):
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      collate_fn=collate, pin_memory=device.type == 'cuda', generator=gen)


def forward(model, batch, embedding):
    if bool((batch['player'] != 0).any()):
        raise ValueError('Target player IDs must all be zero')
    return model(batch['board'], batch['player'], batch['time'], batch['legal'], embedding_override=embedding)


@torch.no_grad()
def evaluate(model, batches, device, embedding):
    model.eval()
    score = Score()
    for batch in batches:
        batch = batch_to_device(batch, device)
        score.add(forward(model, batch, embedding), batch['target'])
    result = score.as_dict()
    if not result['decisions'] or not np.isfinite(result['nll']):
        raise ValueError('Empty or non-finite evaluation')
    return result


def adapt(model, batches, val, device, initial, baseline_val, args):
    # eval() freezes BatchNorm running statistics, not autograd for the embedding.
    model.eval()
    personal = torch.nn.Parameter(initial.detach().clone())
    opt = torch.optim.Adam([personal], lr=args.lr)
    best_vector = initial.detach().clone()
    best_val = baseline_val
    best_epoch, stale = 0, 0
    for epoch in range(1, args.epochs + 1):
        train_score = Score()
        for batch in batches:
            batch = batch_to_device(batch, device)
            opt.zero_grad(set_to_none=True)
            logits = forward(model, batch, personal)
            loss = F.cross_entropy(logits, batch['target'])
            objective = loss + args.regularization * (personal - initial).square().sum()
            objective.backward()
            torch.nn.utils.clip_grad_norm_([personal], 1.)
            opt.step()
            train_score.add(logits.detach(), batch['target'], loss_sum=float(loss.detach()) * len(batch['target']))
        current = evaluate(model, val, device, personal)
        print(json.dumps({'epoch': epoch, 'train': train_score.as_dict(), 'val': current}), flush=True)
        if current['nll'] < best_val['nll']:
            best_vector, best_val = personal.detach().clone(), current
            best_epoch, stale = epoch, 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    return best_vector, best_val, best_epoch


def aggregate(players, budgets):
    output = {}
    for budget in budgets:
        rows = [p['results'][str(budget)]['test'] for p in players]
        total = sum(r['decisions'] for r in rows)
        output[str(budget)] = {'players': len(rows), 'decisions': total,
            'macro': {k: sum(r[k] for r in rows) / len(rows) for k in ('top1', 'top3', 'nll')},
            'micro': {k: sum(r[k] * r['decisions'] for r in rows) / total for k in ('top1', 'top3', 'nll')}}
    for budget in budgets:
        row = output[str(budget)]
        for mode in ('macro', 'micro'):
            row[mode]['top1_delta_pp'] = 100 * (row[mode]['top1'] - output['0'][mode]['top1'])
    return output


def run(args, root, model, fingerprint, device):
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['checkpoint_sha256'] != fingerprint:
        raise ValueError('Prepared data associated with a different checkpoint')
    if not manifest['players']:
        raise ValueError('No prepared players. Run --stage prepare first.')
    budgets = manifest['budgets']
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    initial = model.population_embedding().detach().clone()
    players = []
    for info in manifest['players']:
        folder = root / info['folder']
        print(f'\n=== {info["folder"]} ===', flush=True)
        train_ds = DecisionDataset(folder, 'target_adapt')
        val = loader(DecisionDataset(folder, 'target_val'), args.batch_size, device)
        test = loader(DecisionDataset(folder, 'target_test'), args.batch_size, device)
        records = np.memmap(train_ds.path, dtype=RECORD_DTYPE, mode='r')
        order = info['game_order']['target_adapt']
        baseline_val = evaluate(model, val, device, initial)
        # Select all embeddings on validation only, before looking at test results.
        vectors = {0: initial}
        results = {'0': {'adaptation_games': 0, 'adaptation_decisions': 0,
                         'best_epoch': 0, 'validation': baseline_val}}
        for budget in budgets[1:]:
            if len(order) < budget:
                raise ValueError('Insufficient adaptation games')
            seed_everything(args.seed)
            indices = np.flatnonzero(np.isin(records['game_id'], order[:budget])).tolist()
            if len(np.unique(records['game_id'][indices])) != budget:
                raise ValueError('Adaptation game count mismatch')
            batches = loader(Subset(train_ds, indices), args.batch_size, device, shuffle=True, seed=args.seed)
            print(f'Budget {budget} games, {len(indices)} decisions', flush=True)
            vector, val_result, epoch = adapt(model, batches, val, device, initial, baseline_val, args)
            vectors[budget] = vector
            results[str(budget)] = {'adaptation_games': budget, 'adaptation_decisions': len(indices),
                                    'best_epoch': epoch, 'validation': val_result,
                                    'embedding_l2_change': float((vector - initial).norm().item())}
            torch.save({'embedding': vector.cpu(), 'target_player': info['player'], 'budget': budget,
                        'trained_parameters': int(vector.numel()), 'checkpoint_sha256': fingerprint,
                        'best_epoch': epoch}, folder / f'embedding_{budget}.pt')
        for budget in budgets:
            results[str(budget)]['test'] = evaluate(model, test, device, vectors[budget])
        baseline = results['0']['test']
        for row in results.values():
            row['test_top1_delta_pp'] = 100 * (row['test']['top1'] - baseline['top1'])
            row['test_nll_delta'] = row['test']['nll'] - baseline['nll']
        player_result = {'player_id': info['folder'], 'games': info['games'], 'decisions': info['decisions'],
                         'results': results}
        write_json(folder / 'results.json', player_result)
        players.append(player_result)
        print(json.dumps(player_result, indent=2), flush=True)
    output = {'checkpoint_sha256': fingerprint, 'config': {'blocks': len(model.blocks), 'use_time': model.use_time},
              'embedding_dimensions': initial.numel(), 'budgets': budgets, 'seed': args.seed,
              'training': {'epochs': args.epochs, 'patience': args.patience, 'lr': args.lr,
                           'regularization': args.regularization, 'batch_size': args.batch_size,
                           'selection': 'minimum validation NLL including epoch 0'},
              'players': players, 'aggregate': aggregate(players, budgets)}
    write_json(root / 'personalization_results.json', output)
    print(json.dumps(output['aggregate'], indent=2), flush=True)
    print(f'Results saved to {root / "personalization_results.json"}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=('prepare', 'run'), required=True)
    p.add_argument('--data', default='data/processed_50k')
    p.add_argument('--checkpoint', default='runs/population_50k_8blocks.pt')
    p.add_argument('--out', default='runs/personalization_pgn')
    p.add_argument('--pgn', default='')
    p.add_argument('--player', default='')
    p.add_argument('--population-pgn', default='')
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--patience', type=int, default=5)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--lr', type=float, default=.005)
    p.add_argument('--regularization', type=float, default=.01)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='auto')
    args = p.parse_args()
    if min(args.epochs, args.patience, args.batch_size) < 1:
        p.error('Counts must be positive')
    if args.lr <= 0 or args.regularization < 0:
        p.error('Invalid learning rate or regularization')
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    device = select_device('cpu' if args.stage == 'prepare' else args.device)
    model, ck = load_checkpoint(args.checkpoint, device)
    meta = read_metadata(args.data)
    if ck['metadata'] != meta:
        raise ValueError('Population dataset metadata does not match checkpoint')
    if meta.get('target_player'):
        raise ValueError('Expected original population checkpoint without a preselected target')
    fingerprint = digest(args.checkpoint)
    if args.stage == 'prepare':
        prepare(args, root, meta, fingerprint)
    else:
        print(f'Device: {device}', flush=True)
        run(args, root, model, fingerprint, device)


if __name__ == '__main__':
    main()
