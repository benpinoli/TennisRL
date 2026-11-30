"""Shared, analytic split-step normal-force pulse (experimental, no leg rig).

Time is seconds since opponent racket contact. The same normalized landing
pulse is used by every athlete. The only per-player modulation in the peak
push limit is leg/endurance fatigue and a mild mass allometry.
"""
import numpy as np

LANDING_S = .14
RISE_S = .024
PULSE_S = .12
MOTOR_CREDIT_S = .055
SHARED_PEAK_MPS2 = 12.5
REFERENCE_MASS_KG = 78.
# A hop whose total flight is LANDING_S lands with downward speed g*T/2;
# a triangular excess normal-force pulse integrates to that impulse.
EXCESS_NORMAL_PEAK = LANDING_S/PULSE_S


def pulse(time,xp=np):
    u=time-LANDING_S
    return xp.maximum(0.,xp.minimum(u/RISE_S,(PULSE_S-u)/(PULSE_S-RISE_S)))


def pulse_integral(time,xp=np):
    u=time-LANDING_S
    r=xp.clip(u,0.,RISE_S)
    d=xp.clip(u-RISE_S,0.,PULSE_S-RISE_S)
    return r*r/(2*RISE_S)+d-d*d/(2*(PULSE_S-RISE_S))


def mean_pulse(start,end,xp=np):
    return xp.clip((pulse_integral(end,xp)-pulse_integral(start,xp))/xp.maximum(end-start,1e-8),0.,1.)


def shared_peak(mass,impairment,xp=np):
    # F_muscle ~ m^(2/3) is a provisional allometric prior, giving a ~ m^(-1/3).
    return SHARED_PEAK_MPS2*(REFERENCE_MASS_KG/xp.maximum(mass,1.))**(1/3)*(1-.30*impairment[0]-.10*impairment[3])


def motor_wait(reaction,readiness,mode,xp=np):
    """0 V8, 1 joint, 2 pulse only, 3 earlier onset only.

    The existing reaction number is effective combined latency. The shared
    saved motor component is not a claim of faster visual perception.
    """
    credit=xp.where((mode==1)|(mode==3),MOTOR_CREDIT_S,0.)
    landing=xp.where((mode==1)|(mode==2),LANDING_S,0.)
    return xp.maximum(readiness,xp.maximum(landing,xp.maximum(0.,reaction-credit)))


def force_limits(body,peak,p,traction_g,xp=np):
    """Traction limits additional push-off; retain effective running caps.

    Existing running acceleration/braking are already functional limits (a
    gait averages its own varying normal force), not a static mg model.
    A slippery split-step can fail to improve them; it cannot alter them.
    """
    cap=traction_g*(1+EXCESS_NORMAL_PEAK*p)
    allowed=xp.minimum(peak,cap)
    a=body.acceleration+p*xp.maximum(0.,allowed-body.acceleration)
    b=body.braking+p*xp.maximum(0.,allowed-body.braking)
    return a,b
