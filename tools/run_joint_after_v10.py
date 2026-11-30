"""Durable queue: wait for V10 completion; qualify mechanics; launch joint PPO."""
import argparse,hashlib,json,os,shutil,signal,subprocess,sys,time
from pathlib import Path
import numpy as np
from tools.train_joint import write,mirror,sha

def qualify(report,mode):
    a=json.loads(report.read_text());idx=a['modes'].index(mode);s=a['summary'][a['labels'][idx]]
    totals=[{k:sum(x['results'][i][k] for x in a['rows']) for k in a['rows'][0]['results'][i]} for i in (0,idx)]
    base,new=totals;drop=new['returns']/max(1,new['decisions'])-base['returns']/max(1,base['decisions'])
    passed=(s['ci95'][0]>=-.02 and drop>=-.03 and new['racket_overlimit']==0 and new['resolved']>=.99*a['points_per_mode'])
    return dict(mode=mode,passed=bool(passed),win_delta=s['win_delta'],ci95=s['ci95'],contact_delta=drop,baseline=base,variant=new)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--v10',required=True,type=Path);p.add_argument('--v12',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--backup',required=True,type=Path);p.add_argument('--v10-backup',required=True,type=Path);a=p.parse_args()
    out=a.out.resolve();backup=a.backup.resolve();out.mkdir(parents=True,exist_ok=True);backup.mkdir(parents=True,exist_ok=True);v10=a.v10.resolve();v12=a.v12.resolve();v10b=a.v10_backup.resolve()
    stop=False;child=None
    def halt(*_):
        nonlocal stop
        stop=True
        if child is not None and child.poll() is None:child.send_signal(signal.SIGTERM)
    signal.signal(signal.SIGTERM,halt);signal.signal(signal.SIGINT,halt)
    def status(phase,**kw):
        val=dict(phase=phase,pid=os.getpid(),target_points=1000064,**kw)
        write(out/'queue-status.json',val);write(backup/'queue-status.json',val)
    def run(args,log,phase,**kw):
        nonlocal child
        with (out/log).open('a') as h:
            child=subprocess.Popen([sys.executable,'-u','-m',*args],stdout=h,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONPATH':'.'});status(phase,child_pid=child.pid,**kw)
            rc=child.wait();child=None
        if stop:status('paused');return False
        if rc:raise RuntimeError(f'{phase} exited {rc}; see {log}')
        return True
    try:
        while not stop:
            state=json.loads((v10/'status.json').read_text())
            if state['phase']=='completed_target':break
            if state['phase']=='failed' or state['phase']=='paused':raise RuntimeError('V10 did not complete: '+state['phase'])
            if time.time()-(v10/'status.json').stat().st_mtime>300:
                raise RuntimeError('V10 status stale for five minutes; verify its process before resuming queue')
            status('waiting_for_v10',v10_phase=state['phase'],v10_points=state['points_checkpointed'],v10_target=state['first_target_points']);time.sleep(30)
        if stop:status('paused');return
        expected=state['first_target_points'];model=v10/f'checkpoint_{state["update"]:05d}.npz'
        if expected!=5000064 or not model.exists():raise RuntimeError('Expected exact final V10 checkpoint')
        copy=v10b/f'seed51-point-{expected}.npz'
        if not copy.exists() or sha(copy)!=sha(model):raise RuntimeError('V10 final backup mismatch')
        cstatus=json.loads((v12/'status.json').read_text());cmodel=v12/f'checkpoint_{cstatus["update"]:05d}.npz'
        if cstatus['phase']!='completed_target' or cstatus['points_checkpointed']!=1000064 or sha(cmodel)!=cstatus['sha256']:raise RuntimeError('V12 checkpoint mismatch')
        t=out/'frozen_tactics.npz';c=out/'frozen_controller.npz'
        for src,dest in [(model,t),(cmodel,c)]:
            if dest.exists() and sha(dest)!=sha(src):raise RuntimeError(f'Existing frozen source differs: {dest}')
            if not dest.exists():mirror(src,dest)
            mirror(dest,backup/dest.name)
        decisions=[];selected=None
        # Predeclared sequential fallback; do not tune on the outcome.
        for mode in (6,7,1):
            report=out/f'qualification_mode{mode}.json'
            if not report.exists():
                if not run(['tools.audit_footplant','--model',str(c),'--tactics',str(t),'--seed','92371','--modes','0',str(mode),'--out',str(report)],f'qualification_mode{mode}.log','qualifying_mechanics',mode=mode):return
            mirror(report,backup/report.name)
            result=qualify(report,mode);decisions.append(result);write(out/'qualification.json',decisions);write(backup/'qualification.json',decisions)
            if result['passed']:selected=mode;break
        if selected is None:selected=0
        cmd=['tools.train_joint','--tactics',str(t),'--controller',str(c),'--out',str(out),'--backup',str(backup),'--points','1000000','--footwork',str(selected)]
        if (out/'latest.json').exists():cmd+=['--resume']
        if not run(cmd,'training.log','joint_training_launched',selected_mode=selected,v10_points=expected):return
        terminal=json.loads((out/'status.json').read_text())
        if terminal['phase']!='completed_target' or terminal['points_checkpointed']!=1000064:
            raise RuntimeError('Joint trainer exited without finishing fixed target')
        status('completed_target',selected_mode=selected)
    except Exception as e:
        status('failed',reason=str(e));raise
if __name__=='__main__':main()
