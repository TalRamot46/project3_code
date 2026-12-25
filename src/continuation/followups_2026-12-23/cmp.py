from tm import *
FO={t:json.load(open(f'/home/claude/w/fo_{t}.json')) for t in ('test1','test2','test3','test4','test5','test6')}
def ext(rows,i):   # linear extrapolation in y to the surface from the two deepest points
    a,b=rows[-2],rows[-1]; return b[i]+(b[i]-a[i])*b[0]/(a[0]-b[0])
def co(te,r2=None):
    d=FO[te]; J=d['J'][str(r2 if r2 in(.8,2.1) else None)]; return dict(dP=ext(d['g'],1)/d['Pf'],dx=ext(d['g'],2),R=ext(J['R'],1),D=ext(J['R'],2),q=J['q'])
FIN=dict(test1='test1_Marshak_chi1000_r3',test2='paper',test4='test4_Marshak_chi1000_r3',test5='test5_Marshak_chi1000_r1.5',test6='test6_Marshak_chi1000_r1.5')
def models(te,t,N=6000,b=None,c=None,r2=None,ms_pat=None):
    b=b or M.load_test(te); c=c or M.constants(b); k=co(te,r2); T=t*1e-9; sx,sp=FO[te]['xif']/float(b.h.xsi_f),FO[te]['Pf']/float(b.h.Pf)   # converged eigenvalues
    g=c['a_up']*b.ps.piston_velocity(time=T)*sp**(1/(2-b.omega))/b.h.u_scale(T); mp=M.m_s_patched(b,T)*sp**((1-b.omega)/(2-b.omega)); mf=M.m_f(b,T)*sx; pf=M.p_f(b,T)*sp
    f=lambda G,C:target(N,b.rho0,b.omega,b.gamma_gas,1.4*mp,T,mf,c['a_m'],pf,c['a_p'],G,c['gamma'],C)
    G=g*k['dP']; o={n:f(*a) for n,a in dict(f1=(G,0),jump=(G,1),full=(G,1-k['R'])).items()}
    return dict(t=t,g=g,G=G,eps=mf/mp,pat=mp,mf=mf,pf=pf,J=o['full']['J'],lead=g*k['dx']+k['D']*o['full']['J'],lead_g=g*k['dx'],**{n:o[n]['ms'] for n in o})

def job(a):
    te,t,r2=a; b,c=BENCH(te,r2); m=models(te,t,b=b,c=c,r2=r2); m.update(test=te,r2=r2,a_up=c['a_up'],a_p=c['a_p'],om=b.omega,gamma=c['gamma']); 
    try: m['y3']=cross(te,m,r2)
    except Exception as e: m['y3']=[float('nan')]*2
    return m
_B={}
def BENCH(te,r2):
    if (te,r2) not in _B:
        b=M.load_test(te); c=M.constants(b)
        if r2 is not None:
            from piston_shock import PistonShock
            ps=PistonShock(rho0=b.rho0,omega=b.omega,p0=b.h.Pf*b.h.A**b.h.a3*b.h.B**b.h.b3,tau=b.h.c3,gamma=1+r2); ps.find_xsi_s_bisect(); b.ps=ps; b.gamma_gas=1+r2
        _B[te,r2]=(b,c)
    return _B[te,r2]
def cross(te,m,r2=None,Tc=.3):
    """y at which T = Tc T_s in the front layer, for swallowed matter of finite volume (enthalpy factor kap)"""
    import first_order_front as FF; b=_B[te,r2][0]; f=FF.FrontProblem(b.h); E=FO[te]; f.xif,f.Pf=E['xif'],E['Pf']; k=co(te,r2); kap=(1+1/r2)/(1+1/f.r) if r2 else 1.0; j=-f.c*f.xif
    P=f.Pf*(1+m['G']+k['R']*m['J']); V=m['J']*f.Pf/j**2; xs=np.linspace(np.log(1e-9),np.log(.0995),3000); T=lambda z:(z[2]*z[0]**f.k)**(1/f.beta); out=[]
    for Vp in(0,V):
        if Vp==0: x0=1e-12; Y0=f.front0(f.xif,P,x0)
        else:
          Vh=kap*Vp*(1+1e-6); S=j*(1+1/f.r)*P*(Vh-kap*Vp); x0=max(1e-3*f.k*(kap*Vp)**f.q/(f.q*(1+1/f.r)*j*P**(1-f.n))/f.xif,1e-13); Y0=np.array([Vh,-j*Vh,P-j*j*Vh,S])
        s1,s2=f.march(f.d0,Y0,f.xif,x0,.9,rtol=1e-8,dense=False); s1,s2=f.march(f.d0,Y0,f.xif,x0,.9,rtol=1e-8,dense=True); Y=[s1.sol(max(l,s1.t[0])) if l<=s1.t[-1] else s2.sol(np.log1p(-np.exp(l))) for l in xs]; out.append(1-float(np.exp(np.interp(Tc,[T(z) for z in Y],xs))))
    return out
if __name__=='__main__':
    SIM={}; J=[]
    for te in FIN:
        d=json.load(open(P3/f'results/continuation/paper1/compare/{te}__{FIN[te]}__n3000_per_time.json'))
        for r in d['rows']: SIM[te,r['t_ns']]=(r['sim_m_shock'],r['sim_m_heat']); J.append((te,r['t_ns'],None))
    J+=[(te,t,r2) for te in('test1','test4') for r2 in(.8,2.1) for t in(.5,1,2,5,10)]; J.sort(key=lambda j:(j[0] not in('test5','test6'),j[2] is not None))
    import os; out=json.load(open('cmpc.json')) if os.path.exists('cmpc.json') else []; done={(m['test'],m['t'],m['r2']) for m in out}; J=[j for j in J if j not in done]
    with Pool(2) as p:
        for m in p.imap(job,J):
            m['sim'],m['simh']=SIM[m['test'],m['t']] if m['r2'] is None else (None,None); out.append(m); json.dump(out,open('cmpc.json','w'))
            if m['sim']: print('ok %s %5.1f eps %.3f J %.4f G %+.4f | sim/ patched %.4f f1 %.4f jump %.4f full %.4f | crossing sim %.4f model %.4f (y3 %.4f %.4f)'%(m['test'],m['t'],m['eps'],m['J'],m['G'],m['sim']/m['pat'],m['sim']/m['f1'],m['sim']/m['jump'],m['sim']/m['full'],m['simh']/m['mf'],(1+m['lead'])*m['y3'][1],*m['y3']),flush=True)
            else: print('ok',m['test'],m['r2'],m['t'],'eps %.3f J %.4f G %+.4f f1 %.4f jump %.4f full %.4f lead %.4f y3 %.4f'%(m['eps'],m['J'],m['G'],m['f1']/m['pat'],m['jump']/m['pat'],m['full']/m['pat'],m['lead'],m['y3'][1]),flush=True)
