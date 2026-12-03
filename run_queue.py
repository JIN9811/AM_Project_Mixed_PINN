"""Sequential paired training; an unrelated prerequisite is optional."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import psutil
import experiment as ex
from train import now

OUT = ex.ROOT/'runs/paired_100k'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--wait-for',type=Path,help='Optional prerequisite status JSON with status=completed')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    status_path=OUT/'queue_status.json'
    if status_path.exists():
        old=json.loads(status_path.read_text(encoding='utf-8'))
        if old['status'] not in ('completed','failed') and psutil.pid_exists(old.get('pid',-1)):
            raise RuntimeError('A queue worker is already alive')
        if not args.resume:
            raise RuntimeError('Existing queue; use --resume to retain completed runs')
    state=dict(status='waiting' if args.wait_for else 'ready',pid=os.getpid(),started=now(),updated=now(),
               prerequisite=str(args.wait_for) if args.wait_for else None,schedule=[dict(seed=s,variant=v) for s in ex.read_config()['seeds'] for v in ('full','legacy_matched')],
               completed=[])
    ex.save_json(status_path,state)
    child=None
    try:
        while args.wait_for:
            prerequisite=json.loads(args.wait_for.read_text(encoding='utf-8'))
            state.update(updated=now(),prerequisite_status=prerequisite['status'])
            ex.save_json(status_path,state)
            if prerequisite['status']=='completed':
                break
            if prerequisite['status']=='failed':
                raise RuntimeError('Prerequisite failed; inspect it before continuing')
            prerequisite_pid=prerequisite.get('launcher_pid',prerequisite.get('pid'))
            if prerequisite_pid is not None and not psutil.pid_exists(prerequisite_pid):
                raise RuntimeError('Prerequisite process exited without a terminal status')
            time.sleep(15)
        for item in state['schedule']:
            name=f"{item['variant']}_seed{item['seed']}"
            run=OUT/name
            if (run/'status.json').exists() and json.loads((run/'status.json').read_text(encoding='utf-8'))['status']=='completed':
                state['completed'].append(name)
                continue
            cmd=[sys.executable,'-u','-X','utf8',str(ex.ROOT/'train.py'),'--device',args.device,
                 '--variant',item['variant'],'--seed',str(item['seed']),'--output',str(run)]
            if (run/'latest.pt').exists():
                cmd.append('--resume')
            elif run.exists():
                raise RuntimeError(f'Incomplete run without checkpoint: {run}')
            state.update(status='running',current=name,command=cmd,updated=now())
            logpath=OUT/(name+'.log')
            with logpath.open('a',encoding='utf-8') as log:
                child=subprocess.Popen(cmd,cwd=ex.ROOT,stdout=log,stderr=subprocess.STDOUT,
                                       env=dict(os.environ,PYTHONUTF8='1',PYTHONUNBUFFERED='1'))
                state['child_pid']=child.pid
                while child.poll() is None:
                    state.update(updated=now(),log=str(logpath))
                    if (run/'status.json').exists():
                        state['training']=json.loads((run/'status.json').read_text(encoding='utf-8'))
                    ex.save_json(status_path,state)
                    time.sleep(15)
                if child.returncode:
                    raise RuntimeError(f'{name} failed ({child.returncode}); see {logpath}')
            state['completed'].append(name)
            ex.save_json(status_path,state)
            from compare import compare
            compare(OUT)
        state.update(status='completed',updated=now(),completed_at=now())
        ex.save_json(status_path,state)
    except BaseException as err:
        if child and child.poll() is None:
            child.terminate(); child.wait()
        state.update(status='failed',updated=now(),error=repr(err))
        ex.save_json(status_path,state)
        raise


if __name__=='__main__':
    main()
