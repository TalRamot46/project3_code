"""ideal gas, six drives, 2% noise at 45 points: what density alone and density + pressure give; baseline = one power law through the present position and speed of the shock"""
import noise as Z; from t1 import *; from dens import density_only,prof; from scipy.interpolate import UnivariateSpline
g=1.4; PUL2=dict(PUL); PUL2['decay in steps']=lambda t:1/(1+(t/.12)**1.2)*(1+.25*np.sin(2*np.pi*np.log(t+.02)/1.1)); PUL2['rise and fall']=lambda t:np.minimum(t/.25,1)**.7*np.where(t<.5,1,np.exp(-np.maximum(t-.5,0)/.35))
def smooth(m,l,nz,rng,X,nn=45):
    xn=np.linspace(m[0],m[-1],nn); return UnivariateSpline(xn,np.interp(xn,m,l)+rng.normal(0,nz,nn),k=3,s=nn*max(nz,1e-3)**2)(X)
if __name__=='__main__':
    for n,p in PUL2.items():
        q,s,w,eos,*_,mst=case(p); g=1.4; m=q['m'][w]; X=np.linspace(m[0],m[-1],400); O=[]
        for k in range(16):
            rng=np.random.default_rng(k); nz=.02; ro,pp=np.exp(smooth(m,np.log(q['rho'][w]),nz,rng,X)),np.exp(smooth(m,np.log(q['p'][w]),nz,rng,X)); o=[]
            p2,nn_,_=density_only(eos,X,ro,1.,s,0.); 
            for P,late in((p2,True),(pp,True),(pp,False)):
                m1,t,D=path(eos,X,ro,P,1.,s); a,b=drive(eos,m1,t,D,X,ro,P,n=200,mstar=mst*1.0001,robust=True,late=late); K=(a>1.3*max(t[0],.03)); tr=np.interp(a[K],q['t'],q['rec'][:,0]); kk=q['t']>1.3*max(t[0],.03); o+=[100*np.sqrt(np.mean((np.interp(q['t'][kk],t,m1)/q['ms'][kk]-1)**2)),100*np.sqrt(np.mean((b[K]/tr-1)**2))]
            # power law
            Ds=np.gradient(np.log(q['ms']),np.log(q['t']))[-6]; nb=2*Ds-2; psf=2/(g+1)*(Ds*s)**2/prof(nb,g,0.)(1.); pb=lambda x:psf*prof(nb,g,0.)(1e-3)*x**nb; kk=q['t']>.05; tr=q['rec'][kk,0]; ok=np.isfinite(tr); o+=[100*np.sqrt(np.mean((s*q['t'][kk]**Ds/q['ms'][kk]-1)**2)),100*np.sqrt(np.mean((pb(q['t'][kk])[ok]/tr[ok]-1)**2))]; O.append(o)
        o=np.nanmedian(np.array(O),0); print('%-15s density alone: path %.1f drive %.1f | density+pressure: path %.1f drive %.1f | (path-only part of the drive %.1f) | power law through the end point: path %.1f drive %.1f'%(n,o[0],o[1],o[2],o[3],o[5],o[6],o[7]),flush=True)
