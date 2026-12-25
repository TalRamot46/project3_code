"""Exact solutions with an integrated corona (instead of a power-law extrapolation) between the surface and the matching point xa"""
from ex import *; from ex import _sweep
class Ex2(Ex):
    xa=.008; xe=.0055
    def cont(s,xf,o,brk=tuple(np.r_[.6,.4,np.geomspace(.3,.0085,16)])): return Ex.cont(s,xf,o,brk)
    def ext(s):
        o=s.o; x=o[:,1]; xa=s.xa*s.xf; e=s.e; M=s.M; mu=M['mu']; assert x[-1]<.95*xa,(x[-1]/s.xf); i=lambda v,k:np.interp(v,x[::-1],o[::-1,k]); g=2**(1-mu); Z=[i(v,5) for v in(xa,2*xa)]; s.S0=(g*Z[0]-Z[1])/(g-1); y6=i(xa,6); fF=lambda q:np.interp(np.log(q/s.xf),*s.F)
        Va,Pa,ua=np.exp(i(xa,2)),i(xa,4),i(xa,3); T4a=s.T(Pa,Va)**4; ratio=T4a/(y6/fF(xa)); a=(i(1.15*xa,3)-i(xa/1.15 if xa/1.15>x[-1] else x[-1],3))/np.log(1.15*xa/max(xa/1.15,x[-1])); w=-ua; ga=lambda w,a:e['cu']*w+e['cm']*a; C=xa**mu*ga(w,a)*a**(1-mu)/T4a**(M['b']/4); Ka=s.K(xa,Va,Pa); V0=Va*xa/a
        N=700; L=np.linspace(0,30,N); h=L[1]; xc=xa*np.exp(-L); tp=0.; X=[];T4s=[];tt=[];Ks=[]
        for k in range(N):
            T4=ratio*(y6+tp*s.S0/FS)/fF(xc[k]); R=C*T4**(M['b']/4)/xc[k]**mu
            for _ in range(30):
                F=ga(w,a)*a**(1-mu)-R; dF=e['cm']*a**(1-mu)+(1-mu)*ga(w,a)*a**(-mu); d=F/dF; a=max(a-d,.2*a)
                if abs(d)<1e-12*a: break
            V=V0*a/xc[k]; K=s.K0*T4**(-M['al']/4)*V**-M['lam']*xc[k]**-e['n']; tt.append(tp); T4s.append(T4); Ks.append(K); w+=a*h; q=K*xc[k]; tp+=q*(1-np.exp(-h*.8))/.8 if k==0 else q*h if False else q*(1-np.exp(-h))/1. *1.
        Ks=np.array(Ks); q=Ks*xc; seg=.5*(q[1:]+q[:-1])*h; tt=np.r_[0,np.cumsum(seg)]; sl=np.log(q[-2]/q[-1])/h; tail=q[-1]/max(sl,1e-3); s.ta=tt[-1]+tail; s.kfix=Ks[0]/Ka; s.cor=(xc,s.ta-tt,np.array(T4s)); s.z=sl-1; s.taus=i(xa,0)+s.ta; s.Wt0=y6+s.ta*s.S0/FS; return s.Wt0
    def sweep(s,w=.5):
        o=s.o; x=o[:,1]; xa=s.xa*s.xf; k=x>xa; T4=s.T(o[k,4],np.exp(o[k,2]))**4; tau=s.taus-o[k,0]; xc,tc,T4c=[v[1:] for v in s.cor]
        t=np.r_[0,tc[::-1],tau[::-1]]; B=np.r_[T4c[-1],T4c[::-1],T4[::-1]]; lq=np.log(np.r_[1e-16,xc[::-1]/s.xf,x[k][::-1]/s.xf]); t,i=np.unique(t,return_index=True); B,lq=B[i],lq[i]; TT=np.unique(np.r_[np.linspace(0,t[-1],1500),np.geomspace(1e-6,t[-1],600),t[::max(1,t.size//1500)]]); J,H,Jo=_sweep(np.diff(TT),np.interp(TT,t,B),s.Tb4,XQ,WQ); f=H/J; z=np.interp(TT,t,lq); z,i=np.unique(z,return_index=True); fo=np.interp(z,*s.F); ww=1. if s.F[0].size<3 else w; s.F=(z,ww*f[i]+(1-ww)*fo); s.f0=ww*f[0]+(1-ww)*s.f0; s.bs=ww*Jo/J[0]+(1-ww)*s.bs
