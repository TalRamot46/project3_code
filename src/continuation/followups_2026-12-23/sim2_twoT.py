"""Dirichlet one-temperature runs with optional binary EOS, refined mesh, half-peak shock definition. usage: test r2 refine t_end Tsw"""
import sys,os,time,json; os.environ.setdefault('TQDM_DISABLE','1'); from pathlib import Path
P3=Path('/home/claude/w/p3'); sys.path[:0]=[str(P3/'src/continuation/paper1'),str(P3/'src/theory_extensions')]
import _paths, numpy as np, logging; logging.disable(logging.INFO)
from dataclasses import replace
from au_kwargs import KELVIN_PER_HEV
import sims as S
from hydro_sim.problems.simulation_config import SimulationConfig
from rad_hydro_sim.simulation.iterator import simulate_rad_hydro
from rad_hydro_sim.verification import imc_vs_diffusion as ivd
from test_misalignment import final_results as fr
te,r2,ref,tend,Tsw=sys.argv[1],sys.argv[2],float(sys.argv[3]),float(sys.argv[4]),float(sys.argv[5])
bc=sys.argv[6] if len(sys.argv)>6 else 'Dirichlet'
CH=float(sys.argv[7]); case,cfg=S.case_and_config(te,ref,CH,bc,tend)
if r2!='same': case=replace(case,r_cold=float(r2),T_switch_Kelvin=Tsw/100*KELVIN_PER_HEV)
w=time.time(); _,_,info,h=simulate_rad_hydro(case,SimulationConfig(**cfg)); w=time.time()-w
m=h.m[0]; ri=ivd._initial_density(m,case); F=np.array([fr.fronts(m,h.T_material[k],h.rho[k],h.p[k],ri) for k in range(h.t.size)])
tag=f'{te}_chi{CH:g}_ref{ref:g}'; T=[x for x in (.02,.05,.1,.2,.3,.5,.75,1,1.5,2,3,5,10,20,50) if x<=tend*1.0001]; K=[int(np.argmin(abs(h.t-x*1e-9))) for x in T]; f=lambda a:np.asarray(a[K],np.float32)
Path('runs2T').mkdir(exist_ok=True); np.savez(f'runs2T/{tag}.npz',t=h.t[K],m=m,x=f(h.x),rho=f(h.rho),p=f(h.p),u=f(h.u),T=f(h.T_material),Tr=f(h.T),st=h.t,mh=F[:,0],ms=F[:,1],ri=ri,wall=w)
print('ok',tag,'cells',m.size,'steps',len(info['energy_budget']['t'])-1,'wall %.0f'%w,[(round(x,2),float('%.6g'%F[k,0]),float('%.6g'%F[k,1])) for x,k in zip(T,K) if x>=.5],flush=True)
