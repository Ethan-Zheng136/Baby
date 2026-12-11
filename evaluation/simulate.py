from pathlib import Path
import argparse
import collections
import contextlib
import fcntl
import io
import itertools
import os
import random
import time
import numpy as np
import torch
from libero.libero import benchmark,get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import image_tools,websocket_client_policy
from common import ROOT, PLUS, ARMS, SUITES, MOKA, read, save, digest
from evaluate_baseline import axisangle
from report import finish_suite


def predicates(env):
    domain=env.env
    goals={s[0].lower():s for s in domain.parsed_problem['goal_state']}
    assert set(goals)=={'turnon','on'} and goals['turnon'][1]=='flat_stove_1'
    assert goals['on'][1:] in (['moka_pot_1','flat_stove_1_cook_region'],('moka_pot_1','flat_stove_1_cook_region'))
    def measure():
        return [bool(domain._eval_predicate(goals[k])) for k in ('turnon','on')]
    return measure


def create_env(suite,i):
    task=suite.get_task(i)
    state=suite.get_task_init_states(i)[0]
    for attempt in range(5):
        try:
            env=OffScreenRenderEnv(bddl_file_name=str(Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file),
                                   camera_heights=256,camera_widths=256)
            break
        except Exception as exc:
            if type(exc).__name__!='RandomizationError' or attempt==4:
                raise
    return env,task,state


def query(obs,prompt):
    def camera(k):
        return image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs[k][::-1,::-1]),224,224))
    return {'observation/image':camera('agentview_image'),'observation/wrist_image':camera('robot0_eye_in_hand_image'),
            'observation/state':np.concatenate((obs['robot0_eef_pos'],axisangle(obs['robot0_eef_quat']),obs['robot0_gripper_qpos'])),
            'prompt':prompt}


def rollout(suite,sname,i,arm,ref,client):
    random.seed(10000);np.random.seed(10000);torch.manual_seed(10000)
    tic=time.monotonic()
    env,task,state=create_env(suite,i)
    try:
        assert task.name==ref['name'] and task.language==ref['prompt']
        env.reset()
        obs=env.set_init_state(state)
        for _ in range(30):
            obs,*_=env.step([0,0,0,0,0,0,-1])
        start=digest(env.sim.get_state().flatten())
        start_images=[digest(obs[k]) for k in ('agentview_image','robot0_eye_in_hand_image')]
        moka=sname=='libero_10' and task.name.startswith(MOKA)
        measure=predicates(env) if moka else None
        flags=[measure()] if moka else []
        calls=[]
        steps=0
        success=False
        limit=600 if sname=='libero_goal' else 700
        while steps<limit and not success:
            q=query(obs,task.language)
            if not calls:q['_arm']=arm
            ans=client.infer(q)
            actions=np.asarray(ans['actions'])
            alpha=np.asarray(ans['alpha'])
            raw=np.asarray(ans['raw'])
            assert actions.shape==(10,7) and alpha.shape==raw.shape==(10,) and np.isfinite(actions).all() and np.isfinite(raw).all()
            expected=raw.copy()
            if arm=='base':expected.fill(0.)
            if arm=='main':
                ix=np.argmax(np.abs(raw));expected.fill(0.);expected[ix]=raw[ix]
            np.testing.assert_array_equal(alpha,expected)
            c=dict(start=steps,noise=ans['noise'],alpha=alpha.tolist())
            if moka:
                c['raw']=raw.tolist()
                c['actions']=[]
            for action in actions[:5]:
                obs,_,success,_=env.step(action.tolist())
                steps+=1
                if moka:
                    flags.append(measure())
                    c['actions'].append(action.tolist())
                    assert bool(success)==all(flags[-1])
                if success:break
            c['end']=steps
            calls.append(c)
        return dict(suite=sname,id=i,arm=arm,name=task.name,category=ref['category'],prompt=task.language,
                    initial_state=start,initial_images=start_images,historical_jax_initial_match=start==ref['initial_state_hash'],
                    success=bool(success),steps=steps,calls=calls,stove_pot_by_step=flags,seconds=time.monotonic()-tic)
    finally:
        env.close()


def run(worker,port):
    client=websocket_client_policy.WebsocketClientPolicy('127.0.0.1',port)
    assert client.get_server_metadata()['experiment']=='plus_paired_20261113'
    for sname,n in SUITES.items():
        with contextlib.redirect_stdout(io.StringIO()):
            suite=benchmark.get_benchmark_dict()[sname](0)
        assert len(suite.tasks)==n
        # Interleave all categories/tasks across workers, keep the triple on one host and card.
        order=np.random.default_rng(20261113).permutation(n)
        for ix in order[worker::8]:
            i=int(ix)
            ref=read(PLUS/f'baseline/{sname}/{i:05d}.json')
            paths={a:ROOT/f'episodes/{sname}/{i:05d}/{a}.json' for a in ARMS}
            rows={}
            for arm in list(itertools.permutations(ARMS))[i%6]:
                if paths[arm].exists():
                    rows[arm]=read(paths[arm])
                else:
                    row=rollout(suite,sname,i,arm,ref,client)
                    for other in rows.values():
                        assert row['initial_state']==other['initial_state'],(sname,i,arm)
                        common=min(len(row['calls']),len(other['calls']))
                        assert all(row['calls'][j]['noise']==other['calls'][j]['noise'] for j in range(common))
                    save(paths[arm],row)
                    rows[arm]=row
            print('paired',worker,sname,i,[(a,rows[a]['steps']) for a in ARMS],flush=True)
        save(ROOT/f'state/{sname}_{worker}.done',{'worker':worker,'variants':len(order[worker::8])})
        while not all((ROOT/f'state/{sname}_{k}.done').exists() for k in range(8)):
            time.sleep(30)
        with (ROOT/f'state/{sname}.audit.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not (ROOT/f'reports/{sname}.json').exists():
                finish_suite(sname)
        assert read(ROOT/f'reports/{sname}.json')['variants']==n


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('worker',type=int);parser.add_argument('port',type=int)
    a=parser.parse_args();run(a.worker,a.port)
