"""Continuous synthetic player populations. Defaults are research priors, not
measurements of named professionals. All leaves are numerical for JAX batching.
"""
from enum import IntEnum
from typing import NamedTuple
import numpy as np
from .capabilities import Player


class Stroke(IntEnum):
    FOREHAND = 0
    BACKHAND = 1
    SLICE = 2
    DROP = 3
    LOB = 4
    VOLLEY = 5
    HALF_VOLLEY = 6
    OVERHEAD = 7
    DEFENSIVE_FLICK = 8
    RUNAROUND = 9


class StrokeTable(NamedTuple):
    max_speed: object          # total outgoing m/s
    min_speed: object          # desired horizontal m/s at zero effort
    topspin_limit: object      # rpm (positive)
    backspin_limit: object     # rpm magnitude
    sidespin_limit: object     # rpm magnitude
    axialspin_limit: object    # rpm magnitude
    depth_sigma: object        # intended target error, m
    lateral_sigma: object      # intended target error, m
    pace_sigma: object         # fractional horizontal speed error
    spin_sigma: object         # absolute rpm error
    preparation: object        # seconds
    recovery: object           # seconds
    energy: object             # relative stroke workload
    preferred_height: object   # fraction of standing height
    height_tolerance: object   # fraction of standing height
    failure_prob: object       # baseline missed/mistimed-contact probability
    topspin_reference: object  # ordinary positive-spin intent, rpm (not a ceiling)
    swing_length: object       # maximum terminal swing path length, m
    racket_speed_fraction: object # fraction of body racket-head limit


def default_strokes():
    return StrokeTable(
        np.array([43,39,30,16,27,32,27,42,27,43.], np.float32),
        np.array([11,11,9,3,8,8,8,15,7,11.], np.float32),
        np.array([4400,3200,500,400,2800,1200,1800,1600,1400,4400.], np.float32),
        np.array([500,650,4000,4500,2500,2200,1800,1100,2500,500.], np.float32),
        np.array([1800,1600,2200,1900,1300,1500,1500,1000,1500,1800.], np.float32),
        np.array([800,700,700,500,600,500,600,500,600,800.], np.float32),
        np.array([.48,.58,.52,.65,.76,.62,.80,.72,.90,.60], np.float32),
        np.array([.32,.39,.36,.44,.46,.42,.54,.44,.60,.40], np.float32),
        np.array([.025,.03,.035,.055,.05,.04,.055,.04,.065,.035], np.float32),
        np.array([150,170,190,220,200,190,230,180,250,180.], np.float32),
        np.array([.085,.10,.018,.015,.085,0.,.010,.22,0.,.12], np.float32),
        np.array([.19,.21,.055,.050,.16,.025,.035,.32,.030,.23], np.float32),
        np.array([1,.95,.75,.5,.75,.55,.65,1.2,.65,1.1], np.float32),
        np.array([.62,.62,.55,.55,.55,.68,.30,1.3,.45,.62], np.float32),
        np.array([.52,.48,.45,.45,.55,.67,.30,.55,.55,.48], np.float32),
        np.array([.008,.012,.012,.018,.02,.012,.025,.018,.03,.015], np.float32),
        # ATP groundstroke anchors; remaining strokes are synthetic priors.
        np.array([2750,1850,200,150,1800,600,900,700,800,2850.], np.float32),
        np.array([1.65,1.45,.65,.30,1.20,.25,.22,1.55,.22,1.65],np.float32),
        np.array([1.,.88,.62,.32,.72,.52,.45,1.04,.42,1.],np.float32),
    )


class FatigueParams(NamedTuple):
    """Rates per second and per stroke; order: legs, arm, coordination, endurance."""
    accumulation: object
    recovery: object
    stroke_impulse: object
    response_sensitivity: object  # per-system capability sensitivity
    response_threshold: object    # onset of functional impairment [0,1)


def default_fatigue():
    return FatigueParams(np.array([.006,.0018,.0022,.0045],np.float32),
                         np.array([.005,.003,.003,.0015],np.float32),
                         np.array([.0015,.004,.002,.001],np.float32),
                         np.ones(4,np.float32),np.zeros(4,np.float32))


class Profile(NamedTuple):
    body: Player
    strokes: StrokeTable
    fatigue: FatigueParams
    handedness: int             # right=1, left=-1
    anticipation: float         # fraction of reaction delay reduced (0..1)
    trajectory_sigma: float     # m, uncertainty in planned intercept
    pressure_sensitivity: float # multiplicative error response
    timing_precision: float     # relative precision factor
    balance: float              # relative precision while moving
    strength: float             # relative achievable force/pace
    deception: float            # perception noise induced in opponent
    risk_tolerance: float       # descriptive policy prior; physics not affected
    forehand_preference: float = .65  # 0..1, preference for feasible runaround


def default_profile():
    return Profile(Player(), default_strokes(), default_fatigue(), 1,
                   .15, .12, .25, 1., 1., 1., .15, .5)


# Overlapping centers for speed, acceleration, pace, topspin, precision,
# fatigue-accumulation, reaction time, height, volley and variation.
ARCHETYPES = {
    "aggressive_baseliner": (1.02,1.05,1.12,1.0,.93,1.08,.95,1.,.9,1.),
    "defensive_counterpuncher": (1.08,1.12,.92,1.0,1.16,.82,.92,.98,.9,.95),
    "heavy_topspin": (1.02,1.05,1.02,1.17,1.02,1.0,1.,.99,.9,1.),
    "serve_and_volley": (.98,1.12,1.03,.87,1.0,1.1,.90,1.04,1.26,1.05),
    "big_power": (.89,.90,1.18,.95,.94,1.12,1.05,1.07,.98,1.),
    "all_court": (1.0,1.03,1.0,1.0,1.04,.95,.95,1.,1.15,1.03),
    "flat_striker": (1.0,1.0,1.13,.75,1.02,1.03,1.,1.01,1.,.93),
    "tactical_disruptor": (1.0,1.0,.91,1.05,1.08,.98,.96,.98,1.11,1.25),
    "endurance_specialist": (1.0,1.05,.98,1.02,1.04,.65,.97,.99,.95,1.),
    "explosive_shotmaker": (1.07,1.17,1.15,1.14,.83,1.22,1.0,1.0,.95,1.1),
    "anticipation_specialist": (1.02,1.04,.95,.98,1.14,.9,.75,.98,1.10,1.0),
}


def sample_profile(rng, archetype=None, spread=.055, fatigue_response_spread=0.):
    """Sample a continuous prior around one (or random) overlapping center.

    Use a NumPy Generator. Distinct forehand/backhand capabilities are retained.
    Heights and wingspans are correlated, but not identical; stroke and fitness
    variables have independent perturbations.
    """
    if archetype is None:
        archetype = rng.choice(list(ARCHETYPES))
    base = default_profile()
    factors = np.asarray(ARCHETYPES[archetype]) * np.exp(rng.normal(0.,spread,10))
    speed,acc,pace,spin,precision,load,reaction,height,volley,variation = factors
    h = float(np.clip(base.body.height*height,1.55,2.12))
    wingspan = float(np.clip(h+rng.normal(.035,.075),1.50,2.27))
    body = base.body._replace(
        height=h, wingspan=wingspan, mass=float(np.clip(78*(h/1.83)**2*np.exp(rng.normal(0.,.08)),55,115)),
        max_speed=float(np.clip(7.6*speed,5.8,10.)),acceleration=float(np.clip(8*acc,5.,11.5)),
        braking=float(np.clip(9.5*acc*np.exp(rng.normal(0,.06)),6.,13.)),
        jump_height=float(np.clip(.35*acc+rng.normal(0,.03),.15,.60)),
        reaction_time=float(np.clip(.20*reaction,.11,.34)),
        turn_rate=float(np.clip(10*acc,6.,15.)),
        lateral_speed_fraction=float(np.clip(rng.normal(.92,.035),.79,1.)),
        shoulder_width=float(np.clip(.44*h/1.83,.36,.54)),
        racket_max_speed=float(np.clip(33.*np.sqrt(pace),27.,37.)),
        racket_acceleration=float(np.clip(360.*acc*np.sqrt(pace),260.,460.)),
        racket_braking=float(np.clip(240.*acc,180.,320.)),
        racket_radial_acceleration=float(np.clip(1150.*acc,850.,1450.)),
        racket_prepare_speed=float(np.clip(10.*np.sqrt(acc),8.,12.)),
        racket_prepare_acceleration=float(np.clip(160.*acc,110.,210.)))
    s = base.strokes
    perturb = np.exp(rng.normal(0.,spread,len(Stroke))).astype(np.float32)
    stroke_pace = (pace*perturb).astype(np.float32)
    stroke_pace[[Stroke.VOLLEY,Stroke.HALF_VOLLEY]] *= volley
    spin_f = (spin*np.exp(rng.normal(0.,spread,len(Stroke)))).astype(np.float32)
    variation_f = np.ones(len(Stroke),np.float32)
    variation_f[[Stroke.SLICE,Stroke.DROP,Stroke.LOB]] *= variation
    precision_f = precision*variation_f*np.exp(rng.normal(0.,spread,len(Stroke)))
    spin_cap=np.clip(s.topspin_limit*spin_f,100,5500).astype(np.float32)
    table = s._replace(
        max_speed=np.clip(s.max_speed*stroke_pace, s.min_speed+2.,52.).astype(np.float32),
        topspin_limit=spin_cap,
        topspin_reference=np.minimum(s.topspin_reference*spin_f,.95*spin_cap).astype(np.float32),
        backspin_limit=np.clip(s.backspin_limit*variation_f*spin_f,100,6500).astype(np.float32),
        sidespin_limit=(s.sidespin_limit*spin_f).astype(np.float32),
        depth_sigma=(s.depth_sigma/precision_f).astype(np.float32),
        lateral_sigma=(s.lateral_sigma/precision_f).astype(np.float32),
        pace_sigma=(s.pace_sigma/precision_f).astype(np.float32),
        spin_sigma=(s.spin_sigma/precision_f).astype(np.float32),
        preparation=(s.preparation/np.sqrt(acc)).astype(np.float32),
        recovery=(s.recovery/np.sqrt(acc)).astype(np.float32),
        failure_prob=np.clip(s.failure_prob/precision_f,.003,.15).astype(np.float32))
    fatigue = base.fatigue._replace(accumulation=(base.fatigue.accumulation*load).astype(np.float32),
                                   recovery=(base.fatigue.recovery/np.sqrt(load)).astype(np.float32))
    if fatigue_response_spread>0:
        fatigue=fatigue._replace(response_sensitivity=np.clip(np.exp(rng.normal(0.,fatigue_response_spread,4)),.5,1.8).astype(np.float32),
                                 response_threshold=np.clip(rng.normal(.12,.08,4),0.,.40).astype(np.float32))
    return base._replace(body=body,strokes=table,fatigue=fatigue,
                         handedness=int(rng.choice([-1,1],p=[.12,.88])),
                         anticipation=float(np.clip(.15+(1-reaction)*.60,0.,.5)),
                         trajectory_sigma=float(np.clip(.12/precision,.04,.30)),
                         pressure_sensitivity=float(np.clip(rng.normal(.25,.10),.0,.6)),
                         timing_precision=float(precision),balance=float(np.sqrt(acc*precision)),
                         strength=float(np.sqrt(pace)),deception=float(np.clip(.15*variation,.02,.35)),
                         risk_tolerance=float(np.clip(rng.normal(.5+(pace-1)*.4,.12),0,1)),
                         forehand_preference=float(np.clip(.65+(pace-1)*.4+(.95-precision)*.25,.2,.9)))


def sample_population(seed=0, size=22, spread=.055, fatigue_response_spread=0.):
    """Stratify through all archetype centers, then repeat, shuffling order."""
    if size < 1 or spread < 0 or fatigue_response_spread<0:
        raise ValueError("Expected positive size and nonnegative spread")
    rng = np.random.default_rng(seed)
    labels = list(ARCHETYPES)
    names = [labels[i%len(labels)] for i in range(size)]
    rng.shuffle(names)
    return names, [sample_profile(rng,n,spread,fatigue_response_spread) for n in names]
