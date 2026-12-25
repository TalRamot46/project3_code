from exact import *; import exact
S=json.load(open(P3/'results/validation_suite/garnier_line/summary.json'))
def one(a):
    g,rho0,r2=a; m=S[f'model/{g}/eps0.25']; tau=Fr(m['point']['tau']).limit_denominator(5000); e=Exact(tau,rho0,gam2=1+r2).solve(); mf=e.xif*e.ms; ms=float(np.exp(e.lms)); Vp,Up,Pp=e.best[4]; o=e.shot(e.xif,e.lms,1e-2,dense=True); f=e.f
    x=np.exp(np.linspace(np.log(1e-9),np.log(.0999),4000)); b=o[0].sol; T=[]
    for l in np.log(x):
        z=b(max(l,o[0].t[0])) if l<=o[0].t[-1] else o[1].sol(np.log1p(-np.exp(l))); T.append((z[2]*z[0]**f.k)**(1/f.beta))
    y3=1-float(np.exp(np.interp(.3,T,np.log(x)))); return dict(pt=g,rho0=rho0,r2=r2,mf=mf,ms=ms,eps=mf/ms,mc=mf*y3,J=(f.c*e.xif)**2*Vp/Pp,mf0=float(e.h.xsi_f)*e.ms,am=-f.c,Pm=(Pp+(f.c*e.xif)**2*Vp)/float(e.h.Pf))
if __name__=='__main__':
    for a in [(g,S[f'model/{g}/eps0.25']['rho0'],r2) for g in('G5','G1') for r2 in(.25,.8,2.1)]: print('ok',one(a),flush=True)
