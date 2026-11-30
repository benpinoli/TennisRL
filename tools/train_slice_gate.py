"""Run a fixed target or conditional slice-gated training experiment with durable checkpoints.

Only the predeclared evaluation gate controls the second stage. Checkpoints,
metrics and audit JSON are retained. SIGTERM pauses the current training child
at its next completed update. Re-running the controller resumes exactly from
the latest full checkpoint and any saved gate decision.
"""
import argparse,hashlib,io,json,math,os,signal,subprocess,sys,time
from pathlib import Path
import numpy as np

BATCH=128
THRESHOLD=.5

def atomic(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name('.'+path.name+'.tmp');tmp.write_bytes(data);os.replace(tmp,path)

def write_json(path,obj):atomic(path,(json.dumps(obj,indent=2)+'\n').encode())

def latest(out):
    p=out/'latest.npz'
    if not p.exists():return None,None
    blob=p.read_bytes()
    with np.load(io.BytesIO(blob),allow_pickle=False) as f:
        assert {'params_actor_w','params_actor_b','adam_count','key','bank_actor_w'}.issubset(f.files)
        meta=json.loads(str(f['metadata']))
    return blob,meta

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True,type=Path);p.add_argument('--backup',required=True,type=Path);p.add_argument('--first-target',type=int,default=1_000_000);p.add_argument('--second-target',type=int,default=5_000_000);p.add_argument('--audit-points',type=int,default=512);p.add_argument('--simulation-chunk',type=int,default=0);p.add_argument('--simulation-staged',action='store_true');p.add_argument('--split-step-mode',type=int,choices=[0,1,2,3,4],default=4);p.add_argument('--stop-after-first',action='store_true',help='Audit and stop at the first target irrespective of slices');a=p.parse_args();out=a.out.resolve();backup=a.backup.resolve();out.mkdir(parents=True,exist_ok=True);backup.mkdir(parents=True,exist_ok=True)
    first=math.ceil(a.first_target/BATCH);second=math.ceil(a.second_target/BATCH);stop=False;child=None;last=-1
    def sig(signum,frame):
        nonlocal stop
        stop=True
        if child is not None and child.poll() is None:child.send_signal(signal.SIGTERM)
    signal.signal(signal.SIGTERM,sig);signal.signal(signal.SIGINT,sig)
    def status(phase,**kw):
        _,meta=latest(out);state={'phase':phase,'points_checkpointed':meta['cumulative_points'] if meta else 0,'update':meta['update'] if meta else 0,'first_target_points':first*BATCH,'conditional_target_points':None if a.stop_after_first else second*BATCH,'stop_after_first':a.stop_after_first,'split_step_mode':a.split_step_mode,'gate_slice_share':THRESHOLD,'pid':os.getpid(),**kw};write_json(out/'status.json',state);write_json(backup/'status.json',state)
    def mirror():
        nonlocal last
        blob,meta=latest(out)
        if meta is None or meta['update']==last:return
        named=f"seed51-point-{meta['cumulative_points']}.npz";atomic(backup/named,blob);atomic(backup/'seed51-latest.npz',blob);write_json(backup/'latest-checkpoint.json',{'points':meta['cumulative_points'],'update':meta['update'],'sha256':hashlib.sha256(blob).hexdigest(),'checkpoint':named});last=meta['update']
        print('checkpoint backed up',meta['cumulative_points'],flush=True)
    def call(command,phase,log):
        nonlocal child
        with (out/log).open('ab') as stream:
            child=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONPATH':'.'});write_json(out/'child.json',{'phase':phase,'pid':child.pid});status(phase,child_pid=child.pid)
            while child.poll() is None:
                mirror();status(phase,child_pid=child.pid);time.sleep(15)
            rc=child.wait();mirror();child=None
        if stop:status('paused');return False
        if rc:status('failed',failed_phase=phase,exit_code=rc,log=log);raise RuntimeError(f'{phase} failed; see {out/log}')
        return True
    def train(target):
        _,meta=latest(out);current=meta['update'] if meta else 0
        if current>=target:return True
        cmd=[sys.executable,'-u','-m','tools.train','--policy-model','multinomial','--updates',str(target-current),'--batch','128','--horizon','24','--population','44','--history-size','4','--history-interval','20','--self-play-start','20','--randomize-world','--coverage','--save-every','25','--log-every','25','--seed','51','--controller','flexibility','--simulation-chunk',str(a.simulation_chunk),'--split-step-mode',str(a.split_step_mode),'--out',str(out)]
        if a.simulation_staged:cmd.append('--simulation-staged')
        if meta:cmd.extend(['--resume',str(out/'latest.npz')])
        return call(cmd,f'training_to_{target*BATCH}', 'training.log')
    def audit(target):
        points=target*BATCH;gate=out/f'gate_{points}.json';report=out/f'realism_{points}.json'
        if gate.exists():return json.loads(gate.read_text())
        if not report.exists():
            if not call([sys.executable,'-u','-m','tools.evaluate_realism',str(out/f'checkpoint_{target:05d}.npz'),'--points',str(a.audit_points),'--seed','12023','--out',str(report)],f'audit_{points}',f'audit_{points}.log'):return None
        data=json.loads(report.read_text());assert data['checkpoint_points']==points and data['split_step_mode']==a.split_step_mode;rows=data['results'];launches=sum(r['shot_speed_mph']['count'] for r in rows.values());slices=sum(r['stroke_speed_mph']['SLICE']['count'] for r in rows.values());assert launches>0
        decision={'points':points,'heldout_points':sum(r['points'] for r in rows.values()),'launches':launches,'slices':slices,'slice_share':slices/launches,'mostly_slices':slices/launches>THRESHOLD,'threshold':THRESHOLD,'seed':12023,'scope':'Unselected fixed-policy self-play, full noise, standard/mixed/stress priors equally sampled.'};write_json(gate,decision);write_json(backup/gate.name,decision);atomic(backup/report.name,report.read_bytes());print('gate',decision,flush=True);return decision
    try:
        mirror()
        if not train(first):return
        result=audit(first)
        if result is None:return
        if a.stop_after_first:status('completed_target',gate=result);return
        if not result['mostly_slices']:status('completed_1m_gate_passed',gate=result);return
        if not train(second):return
        result=audit(second)
        if result is None:return
        status('completed_5m_slice_dominance_unresolved' if result['mostly_slices'] else 'completed_5m_gate_passed',gate=result)
    except Exception as e:
        _,meta=latest(out);current=json.loads((out/'status.json').read_text()) if (out/'status.json').exists() else {};status('failed',error=str(e),previous_phase=current.get('phase'));raise
if __name__=='__main__':main()
