"""density alone (and density + pressure) with noise and with a finite spatial resolution"""
from dens import *; from scipy.ndimage import gaussian_filter1d
def get_snap(i,ph,T):
    s=pv.Solution(i);P=s.P;r=Run(i,ph);q=r.at(T);T=q['t'];mh,msh=front(P,q['mc'],q['p'],q['rho']);ms=shock(q,msh); r0=lambda m:P['rho0']*((1-P['om'])*np.asarray(m)/P['rho0'])**(-P['om']/(1-P['om'])); return s,r,q,T,mh,ms,r0,Ideal(P['g'],r0)
def observe(S,res,nz,rng,nn=45,fm=1.25,cut=.95,both=False,tmin=None):
    """density on a grid in x: blur (sigma = res * slab thickness), then noise at nn points; mass from the integral, counted back from the shock"""
    s,r,q,T,mh,ms,r0,eos=S; mc,dm,ro,p=q['mc'],q['dm'],q['rho'],q['p']; x=np.cumsum(dm/ro)-.5*dm/ro; xs=np.interp(ms,mc,x); m0=fm*mh if tmin is None else max(fm*mh,s.ms(tmin)); xa,xb=np.interp([mh,cut*ms],mc,x); L=xs-xa
    g=np.linspace(xa-.6*L,xs+.4*L,8001); h=g[1]-g[0]; R=np.where(g<xs,np.interp(g,x,ro),r0(np.interp(g,x,mc))); Pp=np.interp(g,x,p)
    if res>0: R=gaussian_filter1d(R,res*L/h); Pp=gaussian_filter1d(np.where(g<xs,Pp,0),res*L/h)
    M=np.interp(xs,g,np.r_[0,np.cumsum(.5*(R[1:]+R[:-1])*h)]); M=np.r_[0,np.cumsum(.5*(R[1:]+R[:-1])*h)]-M+ms
    lo=np.interp(m0,M,g); lo=max(lo,xa+2.*res*L); hi=min(xb,xs-2.*res*L); xn=np.linspace(lo,hi,nn); l1=np.log(np.interp(xn,g,R)/r0(np.interp(xn,g,M)))+rng.normal(0,nz,nn); l2=np.log(np.interp(xn,g,Pp))+rng.normal(0,nz,nn); X=np.linspace(lo,hi,400)
    f=lambda l:UnivariateSpline(xn,l,k=3,s=nn*max(nz,1e-3)**2)(X); m=np.interp(X,g,M); return m,np.exp(f(l1))*r0(m),np.exp(f(l2))
def score(S,H,m,ro,p):
    s,r,q,T,mh,ms,r0,eos=S; tt,pp,mm=H; m1,t,Dd=path(eos,m,ro,p,T*1e-9,ms); 
    if t[0]<0: return [np.nan]*3
    a,b=drive(eos,m1,t,Dd,m,ro,p,n=200,robust=True); g=np.isfinite(pp); K=(a>1.2*t[0]); tr=np.exp(np.interp(np.log(a[K]*1e9),np.log(tt[g]),np.log(pp[g]))); k=(tt>1.2*t[0]*1e9)&(tt<=T*1.001); pe=np.interp(tt[k]*1e-9,t,m1)/mm[k]-1; return 100*np.sqrt(np.mean(pe**2)),100*np.sqrt(np.mean((b[K]/tr-1)**2)),t[0]*1e9
if __name__=='__main__':
    for i,T,tm in((5,50.,None),(6,50.,None),(1,2.,None),(3,2.,.05)):
        S=get_snap(i,'sn8',T); print('T%d %g ns'%(i,T))
        for res,nz in((0,0),(0,.02),(0,.05),(.02,.02),(.05,.02)):
            o=[];o2=[]
            for k in range(1 if nz==0 else 24):
                rng=np.random.default_rng(k); m,ro,p=observe(S,res,nz,rng,tmin=tm); H=list(history(S[1],S[0].P,m[0],'sn8')) if k==0 or res else H
                try: p2,n,_=density_only(S[7],m,ro,S[3]*1e-9,S[5],S[0].P['om']); o.append(score(S,H,m,ro,p2))
                except Exception as ex: o.append([np.nan]*3)
                o2.append(score(S,H,m,ro,p))
            o,o2=np.array(o),np.array(o2); print('   resolution %.0f%% of the slab, noise %.0f%% | density alone: path %.1f%%, drive %.1f%%, back to %.2g ns (failed %d) | density+pressure: path %.1f%%, drive %.1f%% (failed %d)'%(100*res,100*nz,*np.nanmedian(o,0),np.isnan(o[:,0]).sum(),*np.nanmedian(o2,0)[:2],np.isnan(o2[:,0]).sum()),flush=True)
