"""V18 functional shot capability field; no articulated joint trajectory.

The envelope coefficients are engineering priors, not player-calibrated.
A continuous, front-facing contact volume is distinct from its comfortable
power/precision locus. A passive effective-racket impact couples pace/spin.
"""
import numpy as np
import jax
import jax.numpy as jnp
from . import strike_zone,racket
from .fatigue import effective_body,effective_fatigue

def enabled(world,player,xp=np):
    if world is None or world.functional_mode is None:return False
    return (world.functional_side<0)|(world.functional_side==player)

def expanded(world,player,xp=np):
    return enabled(world,player,xp)&(world.functional_mode>=2)

def _pad(options,xp):
    off,w,d,ok,k=options
    return xp.concatenate((off,off)),xp.concatenate((w,w)),xp.concatenate((d,d)),xp.concatenate((ok,xp.zeros_like(ok))),xp.concatenate((k,k))

def regions(z,body,fatigue,handedness,hitter,bounces,xp=np,fatigue_params=None,ball_radius=.0335,forward_extension=False):
    """16 adjacent bands: eight outer comfortable + eight inward portions.

    Their union is a continuous bounded volume across lateral/forward
    coordinates and height; neither a reach circle nor a claim of anatomical IK.
    Outer reach never extends laterally beyond the original family envelopes.
    """
    off,w,d,valid,k=strike_zone.options(z,body,fatigue,handedness,hitter,bounces,xp,fatigue_params,ball_radius)
    b=effective_body(body,fatigue,fatigue_params,xp);scale=b.height/1.83;f=1-2*hitter
    side=xp.tile(xp.stack((-handedness*f,handedness*f)),4)
    width_outer=xp.abs(off[:,1])+w/2
    old_inner=xp.maximum(0.,xp.abs(off[:,1])-w/2)
    # On low balls an upward sweep may reach the centerline; a two-handed
    # backhand has a larger inner gap. Compact blocks can reach across body.
    low_sweep=xp.where(z<.60*b.height,.02,.12)*scale
    inner=xp.stack((low_sweep,.20*scale,0.*scale,0.*scale,0.*scale,0.*scale,.10*scale,.10*scale))
    inner=xp.minimum(inner,old_inner)
    # Forward contact remains in front; use a modest depth extension, no
    # behind-body or zero-forward contact. Preserve old outer centers.
    depth=xp.minimum(xp.maximum(d,.38*scale),2*(xp.abs(off[:,0])-.24*scale))
    depth=xp.maximum(depth,.10*scale)
    middle=(old_inner+inner)/2
    inner_off=xp.stack((off[:,0],side*middle),axis=-1)
    inner_w=xp.maximum(0.,old_inner-inner)
    outer_off=xp.stack((off[:,0],side*(width_outer+old_inner)/2),axis=-1)
    outer_w=width_outer-old_inner
    # E37: forward reach is allowed up to .92 reference metres, but at
    # actual contact the lateral/forward combination must obey the
    # same height-dependent radius derived from the legacy outer edge.
    radial2=xp.abs(off[:,0])**2+xp.maximum(width_outer-b.shoulder_width/2,0.)**2
    xmin=.24*scale;xmax=xp.minimum(.92*scale,xp.sqrt(radial2))
    xmid=f*(xmin+xmax)/2
    outer_off=xp.stack((xp.where(forward_extension,xmid,outer_off[:,0]),outer_off[:,1]),axis=-1)
    inner_off=xp.stack((xp.where(forward_extension,xmid,inner_off[:,0]),inner_off[:,1]),axis=-1)
    depth=xp.where(forward_extension,xp.maximum(0.,xmax-xmin),depth)
    valid=valid&((~xp.asarray(forward_extension))|(xmax>xmin))
    # High volleys and overheads are not permission to hit from behind.
    return xp.concatenate((outer_off,inner_off)),xp.concatenate((outer_w,inner_w)),xp.concatenate((depth,depth)),xp.concatenate((valid,valid&(inner_w>1e-6))),xp.concatenate((k,k))

def coupled_reach(z,delta,body,fatigue,handedness,hitter,bounces,xp=np,fatigue_params=None,ball_radius=.0335):
    off,w,_,_,_=strike_zone.options(z,body,fatigue,handedness,hitter,bounces,xp,fatigue_params,ball_radius)
    b=effective_body(body,fatigue,fatigue_params,xp)
    outer=xp.abs(off[:,1])+w/2
    radial2=off[:,0]**2+xp.maximum(outer-b.shoulder_width/2,0.)**2
    actual=delta[0]**2+xp.maximum(xp.abs(delta[1])-b.shoulder_width/2,0.)**2
    ok=actual<=radial2+1e-6
    return xp.concatenate((ok,ok))

def options(world,player,z,profile,fatigue,bounces,xp=np):
    old=_pad(strike_zone.options(z,profile.body,fatigue,profile.handedness,player,bounces,xp,profile.fatigue,world.ball.radius),xp)
    new=regions(z,profile.body,fatigue,profile.handedness,player,bounces,xp,profile.fatigue,world.ball.radius,world.functional_mode>=3)
    return tuple(xp.where(expanded(world,player,xp),n,o) for n,o in zip(new,old))

def matching(world,player,position,ball,profile,fatigue,bounces,xp=np):
    old,k0=strike_zone.matching_options(position,ball[:3],profile.body,fatigue,profile.handedness,player,bounces,xp,profile.fatigue,world.ball.radius)
    old=xp.concatenate((old,xp.zeros_like(old)));k0=xp.concatenate((k0,k0))
    off,w,d,valid,k=regions(ball[2],profile.body,fatigue,profile.handedness,player,bounces,xp,profile.fatigue,world.ball.radius,world.functional_mode>=3)
    err=ball[:2]-position-off
    new=valid&(xp.abs(err[:,0])<=d/2+1e-6)&(xp.abs(err[:,1])<=w/2+1e-6)
    reach=coupled_reach(ball[2],ball[:2]-position,profile.body,fatigue,profile.handedness,player,bounces,xp,profile.fatigue,world.ball.radius)
    new=new&((world.functional_mode<3)|reach)
    return xp.where(expanded(world,player,xp),new,old),xp.where(expanded(world,player,xp),k,k0)

def stroke_eligible(world,player,position,ball,profile,fatigue,bounces,kind,xp=np):
    """Explicit stroke selection must be compatible with the actual volume."""
    m,k=matching(world,player,position,ball,profile,fatigue,bounces,xp)
    drive=((kind==0)|(kind==9))
    comp=(kind==2)|(kind==3)|(kind==4)|(kind==8)|(kind==6)
    selected=xp.where(drive,k==0,xp.where(kind==1,k==1,xp.where(comp,(k==2)|((kind==8)&(k==5)),k==kind)))
    allowed=((kind!=6)|((bounces>0)&(ball[2]<=.40*profile.body.height)&(ball[5]>=0)))&((kind!=7)|(ball[2]>=.90*profile.body.height))
    return xp.any(m&selected)&allowed

def quality(contact,body,table,kind,handedness,xp=np,refined=False):
    """Smooth power/precision quality relative to a comfortable stroke locus."""
    scale=body.height/1.83;z=contact[2]
    compact=(kind==2)|(kind==3)|(kind==5)|(kind==6)|(kind==8)
    # Use the existing anthropometric reference shell for lateral optimum.
    family=xp.where(compact,2,xp.where(kind==7,7,-1))
    off,_,_,_=strike_zone.geometry(z,body,xp.zeros(4),handedness,0,xp,stroke=family)
    back=(-handedness*contact[1])<0
    side=xp.where(kind==1,1,xp.where((kind==0)|(kind==9),0,back.astype(xp.int32)))
    ideal=off[side,1]
    # Overheads are most comfortable above the dominant shoulder, rather
    # than at the lateral groundstroke shell.
    ideal=xp.where(xp.asarray(refined)&(kind==7),xp.where(side==0,-handedness,handedness)*.30*scale,ideal)
    lateral=xp.exp(-((contact[1]-ideal)/(.55*scale))**2)
    floor=xp.where(compact,.68,xp.where(kind==7,.60,.43))
    lateral=floor+(1-floor)*lateral
    depth=.80+.20*xp.exp(-((contact[0]-off[side,0])/(.24*scale))**2)
    hz=(z/body.height-table.preferred_height[kind])/xp.maximum(table.height_tolerance[kind],.12)
    height=.70+.30*xp.exp(-.5*hz*hz)
    return xp.clip(lateral*depth*height,.25,1.)

def ready_time(origin,contact,body,impairment,table,kind,handedness,xp=np):
    """Functional placement/setup duration; no joint-path clock.

    Transfer is an empirical reduced-order proxy. A short preparation allows
    contact, not maximum velocity; available extra time caps power separately.
    """
    compact=(kind==2)|(kind==3)|(kind==5)|(kind==6)|(kind==8)
    sb=racket.stroke_body(body,kind,xp)
    base=racket.compact_time(origin,contact,sb,impairment,xp)
    setup=table.preparation[kind]*(1+.3*impairment[1]+.3*impairment[2])
    return xp.maximum(.055,base*xp.where(compact,.68,.82)+setup)

def timing(world,player,origin,contact,body,impairment,table,kind,handedness,xp=np):
    old=racket.stroke_ready_time(origin,contact,body,impairment,table,kind,xp,handedness)
    if world is None or world.functional_mode is None:return old
    return xp.where(enabled(world,player,xp),ready_time(origin,contact,body,impairment,table,kind,handedness,xp),old)

def impact(incoming,desired,contact,body_velocity,body,impairment,window,required,table,kind,quality,max_ball_speed,spin_scale,hitter,ball):
    """Reduced-order passive collision with bounded terminal head velocity.

    No anatomical pose/recoil path is claimed. A fixed set of head-speed
    fractions is searched for a feasible output closest to the noisy intent;
    flight legality is NOT used in candidate selection.
    """
    v=incoming[3:6];w=incoming[6:9];mass=ball.mass;I=mass*ball.radius**2*ball.inertia_ratio;f=1-2*hitter
    j=mass*(desired[3:6]-v);mag=jnp.linalg.norm(j);axis=j/jnp.maximum(mag,1e-8)
    dw=desired[6:9]-w;perp=dw-jnp.dot(dw,axis)*axis;q=perp*I/(ball.radius*jnp.maximum(mag,1e-8))
    qmax=body.racket_friction/jnp.sqrt(1+body.racket_friction**2);q=q*jnp.minimum(1.,qmax/jnp.maximum(jnp.linalg.norm(q),1e-8))
    n=jnp.sqrt(jnp.maximum(0.,1-jnp.dot(q,q)))*axis-jnp.cross(axis,q)
    # Facing the court with a bounded angular reorientation remains a
    # functional racket-face prior, not an anatomically solved wrist.
    n=racket.face_orientation(n,hitter,window,kind,jnp)
    jn=jnp.dot(j,n);jt=j-jn*n;r=-ball.radius*n;inv=1/mass+1/body.racket_effective_mass
    wanted=v+jnp.cross(w,r)+n*(jn*inv/(1+body.racket_restitution))+jt*(inv+ball.radius**2/I)
    torso=jnp.concatenate((body_velocity,jnp.zeros(1,v.dtype)));rel=wanted-torso
    compact=(kind==2)|(kind==3)|(kind==5)|(kind==6)|(kind==8)
    # Preparation margin controls time available to accelerate the racket.
    power_time=jnp.where(compact,.075,.15)*(1+.35*impairment[1]+.2*impairment[2])
    readiness=jnp.clip((window-required)/power_time,0.,1.)
    fraction=jnp.where(compact,.55,.35)
    cap=body.racket_max_speed*table.racket_speed_fraction[kind]*(.65+.35*quality)*(1-.22*impairment[1]-.10*impairment[2])*(fraction+(1-fraction)*readiness)
    limited=rel*jnp.minimum(1.,cap/jnp.maximum(jnp.linalg.norm(rel),1e-8))
    spin_cap=jnp.maximum(jnp.linalg.norm(w),(jnp.maximum(3600.,1.12*jnp.maximum(table.topspin_limit[kind],table.backspin_limit[kind])))*spin_scale*2*jnp.pi/60)+800*2*jnp.pi/60
    def candidate(a):
        head=limited*a+torso
        vo,wo,impulse=racket.oblique_collision(v,w,head,n,ball,body,jnp)
        # A conditional pace/spin frontier, not independent capped axes.
        # Inherited incoming spin is not counted as newly manufactured spin.
        spin_change=jnp.linalg.norm(wo-w);budget=jnp.linalg.norm(w)+spin_cap
        trade=1.-.16*jnp.clip((spin_change/jnp.maximum(budget,1e-6))**2,0.,1.)
        head_after=head-impulse/body.racket_effective_mass
        before=.5*mass*jnp.sum((v-torso)**2)+.5*I*jnp.dot(w,w)+.5*body.racket_effective_mass*jnp.sum((head-torso)**2)
        after=.5*mass*jnp.sum((vo-torso)**2)+.5*I*jnp.dot(wo,wo)+.5*body.racket_effective_mass*jnp.sum((head_after-torso)**2)
        legal=(vo[0]*f>0)&(jnp.linalg.norm(impulse)>1e-6)&(jnp.linalg.norm(vo)<=max_ball_speed*trade+1e-5)&(jnp.linalg.norm(wo)<=spin_cap+1e-5)&(after<=before+1e-4)&(window+1e-6>=required)
        launch=jnp.concatenate((incoming[:3],vo,wo))
        score=jnp.sum((vo-desired[3:6])**2)+.0001*jnp.sum((wo-desired[6:9])**2)
        brake=jnp.linalg.norm(head_after-torso)/jnp.maximum(body.racket_braking*(1-.20*impairment[1]),1e-5)
        result=racket.Impact(launch,head,wanted,n,impulse,cap,required,jnp.float32(0.),legal,jnp.linalg.norm(head-wanted)>1e-4,contact,brake)
        return result,score
    entries,scores=jax.vmap(candidate)(jnp.linspace(1.,0.,11))
    sel=jnp.argmin(jnp.where(entries.feasible,scores,1e12))
    return jax.tree.map(lambda x:x[sel],entries)
