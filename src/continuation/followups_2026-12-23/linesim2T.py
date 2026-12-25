"""critical-line rad-hydro run with binary EOS: point rho0 r2 N t_end Tsw_eV chi"""
import sys,os,time; os.environ.setdefault('TQDM_DISABLE','1'); from pathlib import Path
P3=Path('/home/claude/w/p3'); sys.path[:0]=[str(P3/'src/validation_suite'),str(P3/'src/theory_extensions'),str(P3/'src'),str(P3/'src/continuation')]
import numpy as np, logging; logging.disable(logging.INFO)
import sim_line as SL, line_models as LM
from dataclasses import replace
from hydro_sim.problems.simulation_config import SimulationConfig
from rad_hydro_sim.simulation.iterator import simulate_rad_hydro
from rad_hydro_sim.verification import imc_vs_diffusion as ivd
KEV=1.160451812e4
def go(pt,rho0,r2,N,tend,Tsw,chi=1000.,save=None):
    P=LM.point(pt); sm=LM.SM(pt,rho0); f={0.25:1.,.8:1.16,2.1:1.47}[r2]; t1=tend*1e-9
    case,cfg=SL.build(P,rho0,0.0,t1,sm.m_f(t1),sm.m_s(t1)*f*1.05,chi,N)
    if r2!=0.25: case=replace(case,r_cold=r2,T_switch_Kelvin=Tsw*KEV)
    PL=os.environ.get('PLANCK_L')
    if PL:
        from twoT_sim import gP_of_L; from coupled_critical import heat_solve; from au_kwargs import au_heat_kwargs; hh=heat_solve(au_heat_kwargs(0.0),0.0); case=replace(case,planck_g_Kelvin=gP_of_L(hh,float(PL),1.78),planck_alpha=1.5,planck_lambda=1.78)
    w=time.time(); _,_,info,h=simulate_rad_hydro(case,SimulationConfig(**cfg)); w=time.time()-w
    j=h.t.size-1; m=h.m[j]; ri=SL._rho_init(m,rho0,P['omega']); mh,ms,pf=ivd.fronts_of_profile(m,h.T_material[j],h.rho[j],h.p[j],ri); mc=m-.5*np.diff(m,prepend=0.0)
    ts=ms and h.T_material[j][(mc>1.1*mh)&(mc<.95*ms)]
    FR=np.array([ivd.fronts_of_profile(h.m[i],h.T_material[i],h.rho[i],h.p[i],SL._rho_init(h.m[i],rho0,P['omega']))[:2] for i in range(h.t.size)])
    if save: np.savez(save,st=h.t,smh=FR[:,0],sms=FR[:,1],t=h.t[j],m=m,x=h.x[j],rho=h.rho[j],p=h.p[j],u=h.u[j],T=h.T_material[j],Tr=h.T[j],ri=ri,mh=mh,ms=ms)
    return dict(mh=mh,ms=ms,cells=int(m.size),wall=w,Tsh=((float(ts.min()/KEV),float(ts.max()/KEV)) if np.size(ts) else None),t=float(h.t[j]))
if __name__=='__main__':
    a=sys.argv; chi=float(a[7]) if len(a)>7 else 1000.; r=go(a[1],float(a[2]),float(a[3]),int(a[4]),float(a[5]),float(a[6]),chi=chi,save=(f'runs2T/PL{os.environ["PLANCK_L"]}_' if os.environ.get('PLANCK_L') else 'runs2T/')+f'line_{a[1]}_{a[2]}_r{a[3]}_N{a[4]}'+('' if False else f'_chi{chi:g}')+'.npz'); print('ok',*a[1:],r,flush=True)
