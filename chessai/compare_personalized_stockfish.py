"""Paired human-move prediction benchmark on held-out personalization games.
Install in chessai/. Requires the existing prepared manifests and saved embeddings.
"""
from __future__ import annotations
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np
import torch

from .common import batch_to_device, load_checkpoint, select_device
from .dataset import DecisionDataset, RECORD_DTYPE, collate
from .encoding import board_planes, move_index, packed_legal_mask
from .personalize_pgn import digest, game_id, write_json
from .prepare import open_pgn, game_decisions

MODELS = ('random_expected', 'stockfish', 'population', 'personalized')


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stockfish', required=True)
    p.add_argument('--checkpoint', default='runs/population_50k_8blocks.pt')
    p.add_argument('--first-root', default='runs/personalization_pgn')
    p.add_argument('--auto-root', default='runs/personalization_auto')
    p.add_argument('--first-pgn', default='data/eenneess.pgn')
    p.add_argument('--auto-pgn-dir', default='data/auto_players')
    p.add_argument('--samples-per-player', type=int, default=300)
    p.add_argument('--nodes', type=int, default=10000)
    p.add_argument('--budget', type=int, default=100, choices=[10,20,50,100])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--device', default='auto')
    p.add_argument('--out', default='runs/stockfish_personalized_comparison.json')
    a = p.parse_args()
    if min(a.samples_per_player, a.nodes, a.batch_size) < 1:
        p.error('Counts must be positive')
    return a


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def plan(a, fingerprint):
    specs, seen_users, seen_games = [], set(), set()
    for root, first in [(Path(a.first_root), True), (Path(a.auto_root), False)]:
        manifest = read_json(root / 'manifest.json')
        if manifest['checkpoint_sha256'] != fingerprint:
            raise ValueError(f'Checkpoint mismatch: {root}')
        if a.budget not in manifest['budgets']:
            raise ValueError(f'Missing budget {a.budget}: {root}')
        if first and len(manifest['players']) != 1:
            raise ValueError('Expected one player in first manifest')
        for info in manifest['players']:
            user = info['player'].casefold()
            sites = info['game_sites']
            if user in seen_users or len(set(sites)) != len(sites) or seen_games.intersection(sites):
                raise ValueError('Duplicate target player or overlapping games')
            seen_users.add(user)
            seen_games.update(sites)
            path = Path(a.first_pgn) if first else Path(a.auto_pgn_dir) / f'{user}.pgn'
            expected = manifest.get('target_pgn_sha256') if first else info.get('pgn_sha256')
            if not path.is_file():
                raise FileNotFoundError(path)
            if expected and digest(path) != expected:
                raise ValueError(f'PGN fingerprint mismatch: {path}')
            folder = root / info['folder']
            emb = folder / f'embedding_{a.budget}.pt'
            ds = DecisionDataset(folder, 'target_test')
            if len(ds) != info['decisions']['target_test']:
                raise ValueError(f'Test size mismatch: {folder}')
            if len(ds) < a.samples_per_player:
                raise ValueError(f'Insufficient test positions: {folder}')
            label = f'P{len(specs)+1:02d}'
            indices = np.sort(np.random.default_rng(np.random.SeedSequence([a.seed,len(specs)])).choice(len(ds),a.samples_per_player,replace=False))
            specs.append(dict(label=label, user=user, info=info, pgn=path, emb=emb, ds=ds, indices=indices))
    if len(specs) != 10:
        raise ValueError(f'Expected 10 players, got {len(specs)}')
    return specs


@torch.inference_mode()
def neural(a, model, spec, fingerprint, device):
    saved = torch.load(spec['emb'], map_location='cpu', weights_only=True)
    if (saved['checkpoint_sha256'] != fingerprint or saved['target_player'].casefold() != spec['user']
            or saved['budget'] != a.budget):
        raise ValueError(f'Wrong embedding: {spec["emb"]}')
    vector = saved['embedding'].to(device)
    initial = model.population_embedding()
    if vector.shape != initial.shape or not torch.isfinite(vector).all().item():
        raise ValueError('Invalid personalized embedding')
    ds, indices = spec['ds'], spec['indices']
    records = np.memmap(ds.path, mode='r', dtype=RECORD_DTYPE)
    rows = []
    test_ids = set(spec['info']['game_order']['target_test'])
    for start in range(0,len(indices),a.batch_size):
        ids = indices[start:start+a.batch_size]
        batch = batch_to_device(collate([ds[int(i)] for i in ids]), device)
        target, legal = batch['target'], batch['legal']
        if (batch['player'] != 0).any().item() or not legal.gather(1,target[:,None]).all().item():
            raise ValueError('Invalid target record')
        hits = {}
        for name, emb in [('population',initial),('personalized',vector)]:
            logits = model(batch['board'],batch['player'],batch['time'],legal,embedding_override=emb)
            top = logits.masked_fill(~legal,-torch.inf).topk(3,dim=1).indices
            eq = top.eq(target[:,None])
            hits[name] = torch.stack([eq[:,0],eq.any(dim=1)],dim=1).cpu().numpy()
        for j,i in enumerate(ids):
            rec = records[int(i)]
            gid = int(rec['game_id'])
            if gid not in test_ids:
                raise ValueError('Sample is outside target_test')
            n = int(batch['legal'][j].sum().item())
            row = dict(player=spec['label'],record_index=int(i),game_id=gid,ply=int(rec['ply']),clock_seconds=float(rec['time'][0]),legal_moves=n,random_expected_top1=1/n,random_expected_top3=min(3,n)/n)
            for name in hits:
                row[name+'_top1'],row[name+'_top3'] = map(int,hits[name][j])
            rows.append(row)
    return rows, records


def engine_eval(a, engine, spec, rows, records):
    selected = defaultdict(dict)
    sites = spec['info']['game_sites']
    for row in rows:
        site = sites[row['game_id']]
        if row['ply'] in selected[site]:
            raise ValueError('Duplicate sampled position')
        selected[site][row['ply']] = row
    remaining = set(selected)
    count = 0
    with open_pgn(spec['pgn']) as f:
        while (g := chess.pgn.read_game(f)) is not None:
            site = game_id(g.headers)
            if site not in remaining:
                continue
            if g.errors:
                raise ValueError(f'PGN errors: {site}')
            wanted = selected[site]
            gid = next(iter(wanted.values()))['game_id']
            rebuilt = game_decisions(g,gid,'target_test',{},spec['user'])
            by_ply = {int(r['ply']):r for r in rebuilt}
            board = g.board()
            for ply,node in enumerate(g.mainline(),1):
                if ply in wanted:
                    row = wanted[ply]
                    rec = records[row['record_index']]
                    if (ply not in by_ply or not np.array_equal(by_ply[ply],rec)
                        or not np.array_equal(board_planes(board),rec['board'])
                        or not np.array_equal(packed_legal_mask(board),rec['legal'])
                        or move_index(node.move,board.turn) != int(rec['target'])):
                        raise ValueError(f'PGN/record mismatch: {spec["label"]} {site} ply {ply}')
                    n = board.legal_moves.count()
                    if n != row['legal_moves']:
                        raise ValueError('Legal move count mismatch')
                    k = min(3,n)
                    lines = engine.analyse(board,chess.engine.Limit(nodes=a.nodes),multipv=k,game=object())
                    lines = sorted(lines,key=lambda x:x.get('multipv',1))
                    moves = [line['pv'][0] for line in lines if line.get('pv')]
                    if len(moves)!=k or len(set(moves))!=k or any(m not in board.legal_moves for m in moves):
                        raise RuntimeError('Incomplete engine MultiPV; increase --nodes and use a new --out')
                    row.update(human_move=node.move.uci(),stockfish_move=moves[0].uci(),stockfish_top1=int(node.move==moves[0]),stockfish_top3=int(node.move in moves))
                    count += 1
                    if count%50==0 or count==len(rows):
                        print(f'  Stockfish {count}/{len(rows)}',flush=True)
                if ply >= max(wanted):
                    break
                board.push(node.move)
            if any('stockfish_top1' not in r for r in wanted.values()):
                raise ValueError(f'Missing sampled ply: {site}')
            remaining.remove(site)
            if not remaining:
                break
    if remaining or count!=len(rows):
        raise ValueError(f'Incomplete PGN: {count}/{len(rows)}')


def summarize(rows):
    if not rows:
        return {'decisions':0}
    return {'decisions':len(rows),'games':len({(r['player'],r['game_id']) for r in rows}),
            **{m:{k:sum(r[m+'_'+k] for r in rows)/len(rows) for k in ('top1','top3')} for m in MODELS}}


def main():
    a = args_parser()
    out = Path(a.out)
    if out.suffix.lower() != '.json':
        raise ValueError('--out must end in .json')
    out.parent.mkdir(parents=True,exist_ok=True)
    cache = out.parent / (out.stem+'_progress')
    cache.mkdir(exist_ok=True)
    fingerprint = digest(a.checkpoint)
    specs = plan(a,fingerprint)
    device = select_device(a.device)
    model, ck = load_checkpoint(a.checkpoint,device)
    model.eval()
    if not ck['config'].get('use_time') or ck['config'].get('blocks') != 8:
        raise ValueError('Expected 8-block time-aware population checkpoint')
    all_rows = []
    with chess.engine.SimpleEngine.popen_uci(a.stockfish) as engine:
        options = {k:v for k,v in {'Threads':1,'Hash':32,'Skill Level':20,'UCI_LimitStrength':False}.items() if k in engine.options}
        engine.configure(options)
        settings = {'checkpoint_sha256':fingerprint,'engine_sha256':digest(a.stockfish),'engine_id':dict(engine.id),'engine_options':options,'nodes':a.nodes,'multipv':3,'budget':a.budget,'samples_per_player':a.samples_per_player,'seed':a.seed,
                    'players':[{'label':s['label'],'user':s['user'],'test_sha256':digest(s['ds'].path),'embedding_sha256':digest(s['emb']),'pgn_sha256':digest(s['pgn']),'indices':s['indices'].tolist()} for s in specs]}
        config = cache/'settings.json'
        if config.exists() and read_json(config)!=settings:
            raise ValueError('Resume settings changed. Use a new --out path.')
        write_json(config,settings)
        print(f'Engine: {engine.id.get("name")}; device: {device}; {len(specs)} players',flush=True)
        for spec in specs:
            label = spec['label']
            path = cache/(label+'.json')
            print(f'=== {label} ===',flush=True)
            if path.exists():
                rows = read_json(path)
                if [r['record_index'] for r in rows]!=spec['indices'].tolist() or any(r['player']!=label or 'stockfish_top1' not in r for r in rows):
                    raise ValueError(f'Invalid cached rows: {path}')
                print('  Resuming: already completed',flush=True)
            else:
                rows,records = neural(a,model,spec,fingerprint,device)
                engine_eval(a,engine,spec,rows,records)
                write_json(path,rows)
            all_rows.extend(rows)
            print(json.dumps(summarize(rows),indent=2),flush=True)
    per_player = {s['label']:summarize([r for r in all_rows if r['player']==s['label']]) for s in specs}
    overall = summarize(all_rows)
    macro = {m:{k:sum(p[m][k] for p in per_player.values())/len(per_player) for k in ('top1','top3')} for m in MODELS}
    output = {'checkpoint_sha256':fingerprint,'engine':{'id':settings['engine_id'],'sha256':settings['engine_sha256'],'options':options,'nodes':a.nodes,'multipv':3},'sample':{'seed':a.seed,'players':len(specs),'samples_per_player':a.samples_per_player,'method':'uniform decisions without replacement within each target_test; equal player weights','adaptation_budget':a.budget},'overall':overall,'macro':macro,'per_player':per_player,'after_ply10':summarize([r for r in all_rows if r['ply']>10]),'clock_at_most_60s':summarize([r for r in all_rows if 0<=r['clock_seconds']<=60]),'notes':['Agreement with actual human moves, not playing strength.','Random is exact expected accuracy, not a sampled guess.','Stockfish uses nominal node budget and MultiPV; no probability distribution or NLL for engine.','Budget 100 chosen after earlier exploratory results; not independent confirmatory test.','Resume saves completed players, not partial players.']}
    with out.with_suffix('.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(all_rows[0]));writer.writeheader();writer.writerows(all_rows)
    write_json(out,output)
    print(json.dumps(output,indent=2),flush=True)
    print(f'Saved: {out} and {out.with_suffix(".csv")}')


if __name__=='__main__':
    main()
