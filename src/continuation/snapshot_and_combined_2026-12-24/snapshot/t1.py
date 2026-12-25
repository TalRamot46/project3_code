from snapinv import *; from hyd import run; import time
def ms_est(p,T,g): t=np.linspace(0,T,20001)[1:]; I=np.cumsum(p(t))*t[0]; return np.sqrt((g+1)*np.cumsum(I)[-1]*t[0])
PUL={'constant':lambda t:1+0*t,'t^-0.45':lambda t:np.maximum(t,1e-9)**-.45,'dip':lambda t:1-.4*np.exp(-((t-.35)/.08)**2),'fall':lambda t:1/(1+(t/.4)**2),'late drop':lambda t:1-.5/(1+np.exp(-(t-.8)/.02)),'ramp':lambda t:.4+.6*np.minimum(t/.7,1)}
def case(p,g=1.4,T=1.,N=3000,f=.04,cut=.97,n=300,**k):
    e=ms_est(p,T,g); q=run(p,T,1.12*e,g=g,N=N,mrec=[f*e],**k); s=q['ms'][-1]; w=(q['m']>f*e*.9999)&(q['m']<cut*s); eos=Ideal(g,1.)
    m,t,Dd=path(eos,q['m'][w],q['rho'][w],q['p'][w],T,s); return q,s,w,eos,m,t,Dd,f*e
if __name__=='__main__':
    for n,p in PUL.items():
        t0=time.time(); q,s,w,eos,m,t,Dd,mst=case(p); sn=(q['m'][w],q['rho'][w],q['p'][w])
        a,b=drive(eos,m,t,Dd,*sn,n=300,mstar=mst); c,d=drive(eos,m,t,Dd,*sn,n=300,mstar=mst,late=False); tr=lambda x:np.interp(x,q['t'],q['rec'][:,0])
        K=lambda a:a>1.15*t[0]; rms=lambda a,b:(lambda a,b:(100*np.sqrt(np.mean((b/tr(a)-1)**2)),100*abs(b/tr(a)-1).max()))(a[K(a)],b[K(a)]); pe=np.interp(q['t'],t,m)/q['ms']-1; k=(q['t']>1.3*t[0])
        print('%-10s %.1fs | path from t=%.3f, rms %.2f%% | drive with the snapshot: %.3f-%.3f, rms %.2f%% max %.1f%% | shock path only: to %.3f, rms %.2f%%'%((n,time.time()-t0,t[0],100*np.sqrt(np.mean(pe[k]**2)),a.min(),a.max())+rms(a,b)+(c.max(),rms(c,d)[0])),flush=True)
