from exact import *
S=json.load(open(P3/'results/validation_suite/garnier_line/summary.json')); TAU={}
def one(a):
    g,ep=a; m=S[f'model/{g}/eps{ep}']; tau=Fr(m['point']['tau']).limit_denominator(5000); rec=dict(pt=g,ep=ep,tau=str(tau),om=m['point']['omega'],rho0=m['rho0'],a_up=m['point']['a_u'],a_p=m['point']['a_p'])
    for en in(False,True):
        e=Exact(tau,m['rho0'],enthalpy=en).solve(); mf=e.xif*e.ms; ms=float(np.exp(e.lms)); Vp,Up,Pp=e.best[4]; j2=(e.f.c*e.xif)**2
        # T=0.3 Ts crossing and pressure/temperature profile
        o=e.shot(e.xif,e.lms,1e-2,dense=True); f=e.f; k=1/f.beta
        x=np.exp(np.linspace(np.log(1e-9),np.log(.2),4000)); 
        def Y(x):
            lx=np.log(x); a,b=o[0].sol,o[1].sol; return np.array([a(min(max(l,o[0].t[0]),o[0].t[-1])) if l<=o[0].t[-1] else b(np.log1p(-np.exp(l))) for l in lx])
        Z=Y(x); T=(Z[:,2]*Z[:,0]**f.k)**k; y3=1-float(np.exp(np.interp(.3,T,np.log(x))))
        rec['ex' if en else 'cp']=dict(mf=mf,ms=ms,eps=mf/ms,J=j2*Vp/Pp,Pm=Pp+j2*Vp,Pp=Pp,Pf0=float(e.h.Pf),xf0=float(e.h.xsi_f),Vp=Vp,Up=Up,y3=y3,mf0=float(e.h.xsi_f)*e.ms)
    s=S.get(f'1T/{g}/eps{ep}/chi1000/N1000'); s2=S.get(f'1T/{g}/eps{ep}/chi1000/N2000',s); am=m['point']['a_m']; t=(s2['t_ns'])**am
    rec.update(ms_sm=m['m_s_SM'],mf_sm=m['m_f_SM'],pf_sm=m['p_f_SM'],eps_sm=m['eps_SM'],ms_sim=s2['m_shock_sim']/t,mh_sim=s2['m_heat_sim']/t,sm_ratio=s2['ms_sim_over_SM']); return rec
if __name__=='__main__':
    J=[(g,ep) for g in('G1','G2','G3','G4','G5') for ep in('0.1','0.25','0.35')]+[('G1','0.32')]; out=[]
    with Pool(2) as p:
        for r in p.imap(one,J):
            out.append(r); c,x=r['cp'],r['ex']; print('ok %s %s eps %.3f | sim/ patched %.4f mom-only %.4f exact %.4f | exact/patched %.4f | heat: sim/patched %.4f, exact crossing/mf_sm %.4f mom-only %.4f | y3 %.4f J %.4f p- %.4f'%(r['pt'],r['ep'],x['eps'],r['sm_ratio'],r['ms_sim']/c['ms'],r['ms_sim']/x['ms'],x['ms']/r['ms_sm'],r['mh_sim']/r['mf_sm'],x['mf']*x['y3']/r['mf_sm'],c['mf']*c['y3']/r['mf_sm'],x['y3'],x['J'],x['Pm']/x['Pf0']),flush=True)
            json.dump(out,open('line15.json','w'))
