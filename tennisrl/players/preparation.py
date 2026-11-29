"""E9b eye-level preparation estimates, provisional not human calibration.

Rows 0..9 follow Stroke; row 10 is backhand volley. Missing/no-fit cells
are nearest/linear interpolated, not declared impossible; geometry gates
remain separate. Values include v6 setup, transfer and terminal swing.
"""
import numpy as np

HEIGHTS=np.array([0.35, 0.65, 1.0, 1.35, 1.65, 1.95, 2.25, 2.4],dtype=np.float32)
REFERENCE=np.array([
    [0.455811, 0.438999, 0.418274, 0.406816, 0.407289, 0.405799, 0.405799, 0.405799],
    [0.462606, 0.44072, 0.461233, 0.451761, 0.451761, 0.451761, 0.451761, 0.451761],
    [0.281738, 0.345581, 0.333524, 0.320162, 0.319548, 0.317585, 0.30058, 0.287573],
    [0.274093, 0.261424, 0.332084, 0.311959, 0.310043, 0.308115, 0.291149, 0.277347],
    [0.449707, 0.432173, 0.408993, 0.388873, 0.377241, 0.36747, 0.35595, 0.35033],
    [0.273542, 0.262152, 0.246597, 0.235429, 0.231468, 0.232867, 0.234474, 0.23463],
    [0.27559, 0.262585, 0.262585, 0.262585, 0.262585, 0.262585, 0.262585, 0.262585],
    [0.542678, 0.542678, 0.542678, 0.542678, 0.542678, 0.547798, 0.556242, 0.556242],
    [0.269555, 0.256824, 0.239648, 0.226807, 0.221395, 0.222756, 0.239738, 0.240551],
    [0.455811, 0.438999, 0.418274, 0.406816, 0.407289, 0.405799, 0.405799, 0.405799],
    [0.271649, 0.329475, 0.316176, 0.298305, 0.297867, 0.295931, 0.280126, 0.26765],
],dtype=np.float32)
SETUP=np.array([.085,.10,.018,.015,.085,0.,.010,.22,0.,.085,0.],dtype=np.float32)

def reference_time(z,body,kind,backhand,xp=np):
    """Height rescaled to the experiment's 1.83 m reference morphology."""
    h=xp.asarray(HEIGHTS);ref=xp.asarray(REFERENCE)
    z=xp.clip(z*1.83/body.height,h[0],h[-1]);row=xp.where((kind==5)&backhand,10,kind)
    i=xp.clip(xp.sum(z>=h)-1,0,len(HEIGHTS)-2)
    mix=(z-h[i])/(h[i+1]-h[i]);return ref[row,i]*(1-mix)+ref[row,i+1]*mix,xp.asarray(SETUP)[row]
