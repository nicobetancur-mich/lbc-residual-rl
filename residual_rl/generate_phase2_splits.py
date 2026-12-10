"""Deterministic route-pair splits, independent of policy outcomes."""
import argparse
import json
import random
from pathlib import Path
import carla
import numpy as np
from agents.navigation.global_route_planner import GlobalRoutePlanner
from agents.navigation.global_route_planner_dao import GlobalRoutePlannerDAO
from residual_rl.carla_env import TRAIN_ROUTES


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--port',type=int,default=2000)
    p.add_argument('--output',default='research_archive/phase2_splits')
    args=p.parse_args()
    root=Path(args.output)
    if root.exists():
        raise FileExistsError(root)
    old=list(TRAIN_ROUTES)+[tuple(map(int,l.split())) for l in Path('residual_rl/heldout_routes.txt').read_text().splitlines() if l.strip()]
    excluded={tuple(sorted(r)) for r in old}
    client=carla.Client('localhost',args.port); client.set_timeout(30)
    m=client.get_world().get_map()
    assert m.name.split('/')[-1] in ('Town01','Town01_Opt'),m.name
    spawns=m.get_spawn_points()
    planner=GlobalRoutePlanner(GlobalRoutePlannerDAO(m,2.5)); planner.setup()
    rng=random.Random(53502)
    # Reserve all historical endpoints from fresh validation and test routes.
    reserved={v for r in old for v in r}
    records=[]
    splits={}
    for split, count in [('test',10),('validation',10),('train',40)]:
        selected=[]; counts={'turn':0,'nonturn':0}; used=set()
        candidates=[(a,b) for a in range(len(spawns)) for b in range(len(spawns)) if a!=b]
        rng.shuffle(candidates)
        for a,b in candidates:
            if tuple(sorted((a,b))) in excluded: continue
            if a in reserved or b in reserved: continue
            if split!='train' and (a in used or b in used): continue
            try:
                route=planner.trace_route(spawns[a].location,spawns[b].location)
            except Exception:
                continue
            if len(route)<3: continue
            xy=np.array([[w.transform.location.x,w.transform.location.y] for w,c in route])
            length=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum())
            if not 60<=length<=350: continue
            commands=sorted({c.name for w,c in route})
            kind='turn' if {'LEFT','RIGHT'}.intersection(commands) else 'nonturn'
            if counts[kind]>=count//2: continue
            counts[kind]+=1; selected.append((a,b)); used.update((a,b)); excluded.add(tuple(sorted((a,b))))
            records.append(dict(split=split,start=a,target=b,length=length,commands=commands,kind=kind))
            print(split,a,b,kind,round(length,1),flush=True)
            if len(selected)==count: break
        if len(selected)!=count: raise RuntimeError(f'Insufficient {split} candidates: {counts}')
        splits[split]=selected
        if split!='train': reserved.update(used)
    root.mkdir(parents=True,exist_ok=False)
    for split,routes in splits.items():
        (root/f'{split}.txt').write_text(''.join(f'{a} {b}\n' for a,b in routes))
    (root/'manifest.json').write_text(json.dumps(dict(seed=53502,map=m.name,records=records),indent=2))
    print('Saved',root)

if __name__=='__main__': main()
