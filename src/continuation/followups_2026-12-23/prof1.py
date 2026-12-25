"""profiles for the figures of Paper 1: first-order ablated region (body force + swallowed enthalpy), target hydro, exact and patched solutions"""
from cmp import *; from exact import Exact,Fr
import first_order_front as FF
def ablated(te,yy):
    b=M.load_test(te); E=FO[te]; f=FF.FrontProblem(b.h).use_exact(E['xif'],E['Pf'],x0=1e-12,ymin=1e-2); sh=E['gamma']; q=E['J']['None']['q']; j=-f.c*f.xif
    def ev(sh_,src,kap):
        p,d=f.first(sh_,src,kap,1e-12,1e-2,dense=True); s1,s2=f.last['s1'],f.last['s2']; Z=np.array([s2.sol(np.log(y)) if y<1-1.0001e-3 else s1.sol(np.log(1-y)) for y in yy]); return Z[:,:4],Z[:,4:8]+d*Z[:,8:12]+p*Z[:,12:16],p,d
    Y0,Yg,pg,dg=ev(sh,1.0,0.0); _,Yj,pj,dj=ev(-q,0.0,1.0); return b,f,Y0,Yg,Yj*f.Pf/j**2,dg,dj*f.Pf/j**2
def patched_shock(b,T,m):
    r=b.ps.solve(mass=np.asarray(m),time=T); return r['pressure'],r['velocity'],r['density']
if __name__=='__main__':
    yy=np.unique(np.concatenate([np.exp(np.linspace(np.log(.0101),np.log(.6),150)),1-np.exp(np.linspace(np.log(1e-8),np.log(.4),250))])); C={(m['test'],m['t']):m for m in json.load(open('cmpc.json')) if m['r2'] is None}; out={'y':yy}
    for te in('test1','test4'):
        b,f,Y0,Yg,Yj,dg,Dj=ablated(te,yy); h=b.h; c=M.constants(b); k=co(te)
        for n,A in dict(Y0=Y0,Yg=Yg,Yj=Yj).items(): out[f'{te}_{n}']=A
        out[f'{te}_Pf']=f.Pf; print('ok',te,'dg %.4f Dj %.4f'%(dg,Dj))
        for t in(.5,1,2,5,10):
            m=C[te,t]; T=t*1e-9; mp=m['pat']; us,ps=h.u_scale(T),h.p_scale(T); vs=us*us/ps
            o=target(6000,b.rho0,b.omega,b.gamma_gas,1.4*mp,T,m['mf'],c['a_m'],m['pf'],c['a_p'],m['G'],c['gamma'],1-k['R'],full=True); MM=np.linspace(0,1.4*mp,6001); s=.5*(MM[1:]+MM[:-1])>m['mf']
            mm=.5*(MM[1:]+MM[:-1])[s]; ms=np.linspace(m['mf']*1.0001,mp*.99999,600); pp,up,rp=patched_shock(b,T,ms*M.m_s_patched(b,T)/mp); sp=m['pf']/M.p_f(b,T); pp=pp*sp; rp=rp
            tag=f'{te}_{t:g}'; out.update({tag+'_mt':mm,tag+'_pt':o['p'][s],tag+'_rt':1/o['v'][s],tag+'_mps':ms,tag+'_pps':pp,tag+'_ups':up,tag+'_rps':rp,tag+'_meta':np.array([m['mf'],mp,o['ms'],m['g'],m['J'],m['lead'],ps,us,vs])})
    # Garnier point rho0=2
    e=Exact(Fr(10,23),2.0).solve(); o=e.shot(e.xif,e.lms,1e-2,dense=True); Y=np.array([o[1].sol(np.log(y)) if y<1-1.0001e-3 else o[0].sol(max(np.log(1-y),o[0].t[0])) for y in yy]); mf=e.xif*e.ms; ms=np.exp(e.lms); r=e.sh.integrate(ms,mf,1e-9,dense=True); mg=np.linspace(mf,ms,400); s=r['sol'].sol(mg)
    from coupled_critical import heat_solve
    from piston_shock import PistonShock
    h=e.h; ps=PistonShock(rho0=2.0,omega=0.0,p0=h.Pf*h.A**h.a3*h.B**h.b3,tau=h.c3,gamma=1.25); ps.find_xsi_s_bisect(); mf0=h.ablated_mass(time=1e-9); ms0=float(np.ravel(ps.shocked_mass(time=1e-9))[0]); mq=np.linspace(mf0,ms0*.99999,400); q=ps.solve(mass=mq,time=1e-9); mh=yy*mf0; H=h.solve(mass=mh,time=1e-9)
    out.update(G_mh=yy*mf,G_ph=Y[:,2]*e.ps,G_Vh=Y[:,0]*e.vs,G_Uh=Y[:,1]*e.us,G_ms=mg,G_p=s[1],G_u=s[0],G_V=(r['A_s']*(mg/ms)**e.sh.kA/s[1])**(1/1.25),G0_mh=mh,G0_ph=H['pressure'],G0_rh=H['density'],G0_ms=mq,G0_p=q['pressure'],G0_r=q['density'],G_meta=np.array([mf,ms,mf0,ms0])); np.savez('prof1.npz',**out); print('ok done',mf/mf0,ms/ms0)
