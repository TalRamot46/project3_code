from mg import *; import rth, sys
mat=sys.argv[1]; dl=float(sys.argv[2]); t1=float(sys.argv[3]); M=MAT[mat]; Bc={'Au':(.169653,.411458),'Cu':(.50678,.39303),'Al':(.56322,.42221)}[mat]; L1,q={'Au':(8.82,.41146),'Cu':(2.95,.39303),'Al':(1.96,.42221)}[mat]
to=np.geomspace(.02,t1,60); mm={'Au':.0208*(t1/2)**.776,'Cu':.0221*(t1/2)**.786,'Al':.0125*(t1/2)**.789}[mat]*1.25
kw=dict(t1=t1,mmax=mm,dlm=dl,tout=to,t0=1e-5,mmin=1e-8)
r0=rth.run(M,'dirichlet',chi=1e4,**kw)['o']; r1=rth.run(M,'transport',Bb=Bc[0],etab=-Bc[1],na=4,**kw)['o']
sm=lambda y,X:np.exp(-.5*((np.log(to)-np.log(X))/.15)**2)@y/np.exp(-.5*((np.log(to)-np.log(X))/.15)**2).sum()
TT=[x for x in(.1,.2,.5,1,2,5,10,20) if x<t1*.95 or x==t1]
def show(n,o): print('%-22s'%n,' '.join('%.4f(%.3f)'%(1-sm(o[:,2]/r0[:,2],x),(1-sm(o[:,2]/r0[:,2],x))*L1*x**q) for x in TT),'| front',' '.join('%.3f'%sm(o[:,1]/r0[:,1],x) for x in TT),flush=True)
print(mat,'t:',TT,'depth',np.round(L1*np.array(TT)**q,1)); show('gray code',r1); R={'gray':r1,'1T':r0,'t':to}
for fl in(None,.2,.02,.002,.0003):
    ed,B,P,kp=groups(ng=6 if fl is None else 16,shape='gray' if fl is None else 'kramers',floor=fl or 0); setg(ed.size-1,B,P); d=run(M,'transport',Bb=Bc[0],etab=-Bc[1],**kw); R[str(fl)]=d['o']; i=np.argmin(abs(LT)); show('multigroup '+('gray' if fl is None else 'kP/kR=%.1f, high %.2f'%(kp[i],P[i,-2])),d['o'])
np.savez(f'runs/mg_{mat}_d{dl:g}.npz',**R)
