import sys, os, numpy as np, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0,'/home/claude/w/p3/src')
import paper_validity as pv
R='/home/claude/w/p3/results/'
F={1:R+"final/test1/runs/cold_%s.npz",2:R+"final/test2/runs/cold_%s.npz",4:R+"final/test4/runs/cold_%s.npz",5:R+"misalignment/cu_long/runs/cold_%s.npz",6:R+"misalignment/al_long/runs/cold_%s.npz"}
def path(i,ph):
    if i!=3: return F[i]%ph
    return {'chi1000':R+"misalignment/test3_on_the_solver/runs/cold_2T_30K_chi1000.npz"}.get(ph, R+"misalignment/test3_photon_leakage/runs/long_cold_%s_keepab.npz"%ph)
HEV=1.160451812e6
class Run:
    def __init__(s,i,ph):
        s.i,s.ph=i,ph; d=np.load(path(i,ph)); s.d={k:d[k] for k in d.files}; s.t=s.d['t']*1e9; s.nc=s.d['ncell'] if 'ncell' in s.d else None
    def f(s,k):
        d=s.d; m=d['m']; n=int(s.nc[k]) if s.nc is not None else m.shape[-1]; m=(m[k][:n] if m.ndim==2 else m).astype(float); dm=np.diff(m,prepend=0.)
        o=dict(t=s.t[k],mr=m,mc=m-dm/2,dm=dm)
        for q in ('rho','p','u','T_material','T_rad','x'):
            if q in d: o[q]=d[q][k][:n].astype(float)
        return o
    def at(s,t): return s.f(int(np.argmin(abs(np.log(np.maximum(s.t,1e-30)/t)))))
