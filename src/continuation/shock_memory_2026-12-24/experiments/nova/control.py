"""Controls: (1) forward transport simulation with the Dante drive against the measured points; (2) closure: simulated path sampled at the same 23 times, with and without the same noise -> same blind procedure."""
import warnings; warnings.filterwarnings('ignore')
from blind import *; from drive_nova import TD; import pickle
sys.path[:0]=['/home/claude/w/exp']; import rth3; from rth3 import run,setdrive,MAT
def sim(scale=1.,r2=None,dl=.015,k=1.,mode='transport'):
    tq=np.r_[0,np.linspace(.002,2.2,600)]; setdrive(tq,np.maximum(np.interp(tq,TD[:,0],TD[:,1]),3.)/100*scale); M=dict(MAT['Al']); M['rho0']=2.7; M['k0']*=k
    d=run(M,mode,Ts=1.,chi=1.,t0=2e-5,t1=1.95,mmin=1e-9,mmax=2.7*150e-4,dlm=dl,tout=np.linspace(.02,1.95,387),r2=r2D(58.) if r2 is None else r2,fT=.3); return d['o'][:,0],d['o'][:,2]/2.7*1e4,d
if __name__=='__main__':
    A=np.r_[CI,TR]; s=np.r_[.5+0*CI[:,0],1.3+0*TR[:,0]]; o=np.argsort(A[:,0]); t,x,sg=A[o,0],A[o,1],s[o]; res={}
    for lab,kw in (('Dante drive',{}),('Dante drive x0.97',dict(scale=.97)),('Dante x1.03',dict(scale=1.03)),('2T diffusion',dict(mode='marshak'))):
        try: ts,xs,d=sim(**kw)
        except Exception as e: print(lab,'failed',e); continue
        r=x-np.interp(t,ts,xs); res[lab]=(ts,xs); c=slice(None); isC=np.isin(t,CI[:,0]); print('%-18s simulated position at .5,1,1.5,1.9 ns: %s | data - simulation: circles mean %+.1f um, triangles mean %+.1f, rms %.1f um, in time %+.3f ns'%(lab,np.round(np.interp([.5,1,1.5,1.9],ts,xs),1),r[isC].mean(),r[~isC].mean(),np.sqrt(np.mean(r**2)),-np.mean(r)/57),flush=True)
    pickle.dump(res,open('/home/claude/w/nova/control.pkl','wb'))
    ts,xs=res['Dante drive']; G=np.round(np.arange(.25,1.16,.05),2); Dm=np.interp(G,TD[:,0],TD[:,1]); rng=np.random.default_rng(3)
    f=lambda r: np.where(G<=r[0].max(),np.interp(G,r[0],r[1]),np.nan)
    for order in(1,2,3):
        q=f(reconstruct(t,np.interp(t,ts,xs),sg,order)); e=100*(q/Dm-1); B=[]
        for k in range(40):
            try: B.append(100*(f(reconstruct(t,np.interp(t,ts,xs)+rng.normal(0,sg),sg,order))/Dm-1))
            except Exception: pass
        B=np.array(B); print('closure order %d, 23 exact points: rms %.1f%% mean %+.1f%% | '%(order,np.sqrt(np.nanmean(e**2)),np.nanmean(e)),np.round(e[::3],1),'| with noise: rms %.1f%%'%np.sqrt(np.nanmean(B**2)),flush=True)
