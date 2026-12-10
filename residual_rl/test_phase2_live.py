import argparse
import numpy as np
from residual_rl.phase2_env import Phase2Env


def main():
    p=argparse.ArgumentParser(); p.add_argument('--port',type=int,default=2000); p.add_argument('--steps',type=int,default=2000); args=p.parse_args()
    for arm in 'ABCD':
        env=Phase2Env(port=args.port,visual_features=True,structured_actions=arm in 'BD',full_route_reward=arm in 'CD',routes=[(180,190)])
        try:
            obs,_=env.reset(seed=42)
            assert obs.shape==(3087,) and np.isfinite(obs).all()
            action=np.zeros(env.action_space.shape,dtype=np.float32)
            junctions=0
            for i in range(args.steps):
                obs,r,terminated,truncated,info=env.step(action)
                assert np.isfinite(obs).all() and np.isfinite(r)
                expected=info['route_cte'] if arm in 'CD' else info['original_lateral_error']
                assert np.isclose(info['reward_terms']['lane'],-.5*min(expected,5))
                assert np.isclose(r,sum(info['reward_terms'].values()))
                if info.get('lane_error_reason')=='junction_disabled' or 'junction' in str(info.get('lane_error_reason','')):
                    junctions+=1
                if i%100==0 or terminated or truncated:
                    print(arm,i+1,'CTE',round(info['route_cte'],3),'lane reward',round(info['reward_terms']['lane'],3),'reason',info.get('lane_error_reason'),flush=True)
                if terminated or truncated: break
            print('PASS',arm,'junction reason frames',junctions,flush=True)
        finally: env.close()

if __name__=='__main__': main()
