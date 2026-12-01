"""Controlled functional capability/noise checks at fixed tennis states."""
import argparse,json
from pathlib import Path
import numpy as np
import jax,jax.numpy as jnp
from tennisrl.env.state import World,stack_profiles,sample_state
from tennisrl.env.action import Action
from tennisrl.env.rally import prepare_attempt
from tennisrl.players import functional,racket,strike_zone
from tennisrl.players.profiles import default_profile
from tennisrl.physics import flight,Event,core

@jax.jit
def shots(keys,state,profiles,a,w):
    def one(k):
        _,e,v,_=prepare_attempt(k,state,a,profiles,w);return v,e
    return jax.vmap(one)(keys)

@jax.jit
def land(launch,active,w):
    n=launch.shape[0]
    def cond(x):i,bs,events,live=x;return (i<1440)&jnp.any(live)
    def step(x):
        i,bs,events,live=x;y,dt,e=jax.vmap(lambda s:core.step(s,1/240,w.ball,w.air,w.court,jnp))(bs)
        hit=live&(e!=int(Event.TIMEOUT));return i+1,jnp.where(live[:,None],y,bs),jnp.where(hit,e,events),live&(~hit)
    _,b,e,_=jax.lax.while_loop(cond,step,(jnp.int32(0),launch,jnp.zeros(n,jnp.int32),active))
    return b,e

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--n',type=int,default=256);p.add_argument('--mode',type=int,default=2);a=p.parse_args()
    pr=default_profile();b=pr.body;profiles=stack_profiles(pr,pr);w=World(functional_mode=a.mode);s=sample_state(jax.random.key(32),profiles,w._replace(functional_mode=None),0.,0.,1)
    specs=[
        ('comfortable FH',0,9.,.55,-1.04,1.1,[0,0],[0]*4,1.,1,.95,.4),
        ('low FH',0,9.,.55,-1.0,.45,[0,0],[0]*4,1.,1,.95,.4),
        ('high FH',0,9.,.55,-1.,1.65,[0,0],[0]*4,1.,1,.95,.4),
        ('jammed FH',0,9.,.55,-.16,1.1,[0,0],[0]*4,1.,1,.95,.4),
        ('moving FH',0,9.,.55,-1.04,1.1,[0,-5.5],[0]*4,1.,1,.95,.4),
        ('fatigued FH',0,9.,.55,-1.04,1.1,[0,0],[.7,.6,.5,.8],1.,1,.95,.4),
        ('center slice',2,8.,.51,0.,.8,[0,0],[0]*4,.6,1,.55,-.6),
        ('center volley short window',5,2.8,.49,0.,1.25,[0,0],[0]*4,.22,0,.55,-.3),
        ('center overhead',7,5.,.55,.15,2.1,[0,0],[0]*4,.8,0,.85,.1),
        ('comfortable FH spin request',0,9.,.55,-1.04,1.1,[0,0],[0]*4,1.,1,.95,.95)
    ];rows=[]
    for label,kind,depth,x,y,z,mv,fat,window,bounce,pace,spin in specs:
        bs=jnp.array([-depth+x,y,z,-18.,0.,-.6,0.,-150.,0.]);st=s._replace(hitter=jnp.int32(0),ball=bs,positions=jnp.array([[-depth,0.],[8.,0.]]),velocities=jnp.array([mv,[0.,0.]],jnp.float32),readiness=jnp.zeros(2),fatigue=jnp.array([fat,[0.]*4],jnp.float32),pressure=jnp.zeros(2),preparation_window=jnp.float32(window),racket_origins=jnp.stack((racket.ready_pose(b,jnp),racket.ready_pose(b,jnp))),incoming_bounces=jnp.int32(bounce))
        target=jnp.array([9.,0.]);act=Action(target,jnp.float32(pace),jnp.array([0.,spin,0.]),jnp.int32(kind),jnp.array([-8.,0.]))
        res={}
        for noise in (0.,1.):
            keys=jax.random.split(jax.random.key(451),a.n if noise else 1);valid,e=jax.device_get(shots(keys,st,profiles,act,w._replace(noise_scale=noise)));active=valid&~e.missed
            landing,event=jax.device_get(land(jnp.asarray(e.launch),jnp.asarray(active),w))
            ground=active&(event==int(Event.GROUND));legal=ground&np.array([bool(core.in_bounds(p,1,w.court,np)) for p in landing[:,:3]])
            v=np.linalg.norm(e.launch[active,3:6],axis=1)*2.23694;rpm=np.linalg.norm(e.launch[active,6:9],axis=1)*60/(2*np.pi)
            sdict=dict(n=len(keys),valid=int(valid.sum()),launched=int(active.sum()),legal=int(legal.sum()),speed_mean_mph=float(v.mean()) if len(v) else None,speed_max_mph=float(v.max()) if len(v) else None,spin_mean_rpm=float(rpm.mean()) if len(rpm) else None,landing_xy_mean=landing[ground,:2].mean(0).tolist() if ground.any() else None,landing_xy_std=landing[ground,:2].std(0).tolist() if ground.any() else None,net=int((active&(event==int(Event.NET))).sum()),out=int((ground&~legal).sum()),cap_violations=int((active&(e.racket_speed>e.racket_limit+1e-4)).sum()),preparation=float(e.racket_preparation[0]))
            if not noise and active[0]:
                f=flight(np.asarray(e.launch[0]),w.ball,w.air,w.court);sdict.update(launch=np.asarray(e.launch[0]).tolist(),reference_event=int(f.event),reference_terminal_xyz=np.asarray(f.state[:3]).tolist())
            res[str(noise)]=sdict
        row=dict(label=label,kind=kind,contact=[x,y,z],body_velocity=mv,fatigue=fat,window=window,bounce=bounce,pace=pace,spin_intent=spin,quality=float(functional.quality(np.array([x,y,z]),b,pr.strokes,kind,pr.handedness,refined=a.mode>=4)),results=res);rows.append(row);print(label,res['0.0'],flush=True)
    a.out.write_text(json.dumps(dict(complete=True,mode=a.mode,scope='Controlled synthetic fixed states; 256 stochastic executions per case, exact deterministic reference flight; not real player measurements.',rows=rows),indent=2)+'\n')
if __name__=='__main__':main()
