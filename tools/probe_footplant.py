"""Offline 1D first-step and braking impulse diagnostic; no dynamics changed."""
import argparse,json
from pathlib import Path
import numpy as np
from tennisrl.players.profiles import default_profile
from tennisrl.players import split_step
from tennisrl.players.fatigue import effective_body,effective_fatigue

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--plot',type=Path);a=p.parse_args()
    profile=default_profile();fat=np.zeros(4);b=effective_body(profile.body,fat,profile.fatigue,np);imp=effective_fatigue(fat,profile.fatigue,np)
    peak=split_step.shared_peak(b.mass,imp,np);g=9.81;dt=.001;times=np.arange(0.,.501,dt);start=split_step.LANDING_S
    rows={}
    for surface,mu in [('hard',.85),('clay',.68),('grass',.58)]:
        accel=[];extra=[]
        for t in times[:-1]:
            f,n=split_step.mean_drive(t,t+dt,4,np)
            ac,br=split_step.force_limits(b,peak,f,mu*g,np,n)
            accel.append(ac if t>=start-1e-8 else 0.);extra.append(max(0.,ac-b.acceleration) if t>=start-1e-8 else 0.)
        dv_extra=float(np.sum(extra)*dt)
        Old=np.r_[0.,np.cumsum(accel)*dt]
        # Extra propulsion impulse only: preserves old integrated first-step
        # budget; no duplicate continuous split boost after the event.
        New=b.acceleration*np.maximum(0.,times-start)+dv_extra*(times>=start)
        # Provisional foot plant: 120 ms, 1.5 bodyweight mean normal force.
        # Continuous base braking cannot be applied again over the same stance.
        plant_time=.12;normal=1.5;plant_cap=min(float(peak),mu*g*normal);dv=plant_cap*plant_time
        brake=[]
        for v0 in (1.5,2.,6.42):
            residual=max(0.,v0-dv);t0=v0/b.braking;d0=v0*v0/(2*b.braking)
            tp=min(plant_time,v0/plant_cap);dp=v0*tp-.5*plant_cap*tp*tp
            brake.append(dict(initial_mps=v0,base_stop_s=float(t0),base_stop_m=float(d0),plant_delta_mps=dv,remaining_mps=residual,
                            plant_then_base_stop_s=float(tp+residual/b.braking),plant_then_base_stop_m=float(dp+residual*residual/(2*b.braking))))
        rows[surface]=dict(traction=mu,extra_split_dv_mps=dv_extra,velocity_at_0p173_mps=[float(Old[173]),float(New[173])],same_end_velocity_difference_mps=float(New[-1]-Old[-1]),
                           plant_time_s=plant_time,plant_mean_normal_bw=normal,plant_cap_mps2=plant_cap,braking=brake)
        if surface=='hard':old,new=Old,New
    d=2.;T=1.2;Tmin=float(np.sqrt(2*d*(1/b.acceleration+1/b.braking)))
    result=dict(scope='Offline 1D illustrative impulse accounting, no simulator or training modifications; stance duration/normal load provisional, not fitted human kinetics.',reference_mass_kg=float(b.mass),base_acceleration_mps2=float(b.acceleration),base_braking_mps2=float(b.braking),shared_peak_mps2=float(peak),surfaces=rows,settling_example=dict(distance_m=d,available_s=T,min_stop_travel_s=Tmin,settle_time_s=T-Tmin))
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    if a.plot:
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
        ax[0].plot(times,old,label='V12 distributed first-step boost',lw=2.5,color='#65778e')
        ax[0].plot(times,new,label='Same extra impulse, compressed at plant',lw=2.5,color='#13847e')
        ax[0].axvline(start,ls='--',color='#555',lw=1);ax[0].set(xlabel='Time after opponent hit (s)',ylabel='Speed along chase direction (m/s)',title='First-step impulse: hard court');ax[0].legend(fontsize=8)
        times2=np.arange(0,0.8,dt)
        startv=6.42;vbase=np.maximum(0,startv-b.braking*times2)
        ax[1].plot(times2,vbase,label='Current base braking',lw=2.5,color='#65778e')
        for surface,color in [('hard','#13847e'),('clay','#bc7148')]:
            cap=rows[surface]['plant_cap_mps2'];T=.12;speed=np.maximum(0,startv-cap*np.minimum(T,times2)-b.braking*np.maximum(0,times2-T))
            ax[1].plot(times2,speed,label=f'{surface.title()} foot plant, then braking',lw=2,color=color)
        ax[1].set(xlabel='Time after brake initiation (s)',ylabel='Speed (m/s)',title='Even a planted foot cannot stop a sprint instantly');ax[1].legend(fontsize=8)
        for x in ax:x.spines[['top','right']].set_visible(False);x.grid(alpha=.15)
        fig.suptitle('V13 candidate mechanics — illustrative, not calibrated',fontweight='bold',fontsize=14);fig.savefig(a.plot,dpi=180,bbox_inches='tight')
if __name__=='__main__':main()
