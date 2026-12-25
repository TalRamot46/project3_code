"""independent check: the project's own rad-hydro code (Python, S_8 and one-temperature diffusion), copper at another drive temperature"""
import os,sys,time; os.environ["TQDM_DISABLE"]="1"; os.environ["LONG_MAT"]=sys.argv[1]; sys.path.insert(0,'/home/claude/w/p3/src')
import logging; logging.disable(logging.INFO)
import numpy as np
from dataclasses import replace
from test_misalignment import al_long as A
tag=sys.argv[9] if len(sys.argv)>9 else ''
name,Tf,tend,dom,cell,cap=sys.argv[2],float(sys.argv[3]),float(sys.argv[4]),float(sys.argv[5]),float(sys.argv[6]),float(sys.argv[7])
case,cfg=A.case_and_config(name,tend)
rf=float(sys.argv[8]) if len(sys.argv)>8 else 1.; case=replace(case,T0_Kelvin=case.T0_Kelvin*Tf,rho0=case.rho0*rf); case=replace(case,x_max=dom/case.rho0)
cfg.update(log_mass_segments=((1.05,cell,.5*dom*.3),(1.004,cap,float("inf"))))
from hydro_sim.problems.simulation_config import SimulationConfig
from rad_hydro_sim.simulation.iterator import simulate_rad_hydro
w=time.time(); _,_,meta,h=simulate_rad_hydro(case,SimulationConfig(**cfg)); m=h.m[0]; r0=A.ivd._initial_density(m,case)
fr=np.array([A.fronts(m,h.T_material[k],h.rho[k],h.p[k],r0) for k in range(h.t.size)])
np.savez(f'/home/claude/w/uni/runs/indep_{sys.argv[1]}_{name}_T{Tf:g}{tag}.npz',t=h.t,m=m,fr=fr,p=np.asarray(h.p[::max(1,h.t.size//80)],'f4'),T=np.asarray(h.T_material[::max(1,h.t.size//80)],'f4'),tk=h.t[::max(1,h.t.size//80)])
print('ok',name,Tf,'cells',m.size,'steps',len(meta["energy_budget"]["t"]),'%.0fs'%(time.time()-w),'fronts',fr[-1],flush=True)
