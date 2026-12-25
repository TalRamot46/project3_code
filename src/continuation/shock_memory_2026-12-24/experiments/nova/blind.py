"""BLIND reconstruction of the Nova hohlraum temperature from the aluminum shock breakout points alone. No parameter is adjusted.
Shocked side: measured Hugoniot D=6.511+1.167u -> effective gamma at the mean velocity. Ablation: Chain('Al') of the draft (bath condition, finite optical depth, memory of the ablated mass)."""
import sys; sys.path[:0]=['/home/claude/w/port','/home/claude/w/mem','/home/claude/w/nova','/home/claude/w/exp']
import os; os.chdir('/home/claude/w/port'); from chain import Chain; from radinv import p2T; from cinv import invert
import numpy as np, json; from data_nova import C as CI,T as TR
r2D=lambda D:2*(D*1.167/(D-6.511)-1); RHO=2.70; ch=Chain('Al',True); ch0=Chain('Al',False)
def path(t,x,sig,order,tt):
    """ln x = polynomial in ln t"""
    X=np.log(t); w=x/sig; c=np.polyfit(X,np.log(x),order,w=w); return np.exp(np.polyval(c,np.log(tt))),np.exp(np.polyval(c,np.log(tt)))*np.polyval(np.polyder(c),np.log(tt))/tt,c
def reconstruct(t,x,sig,order=2,Dref=None,chain=ch,t0=.12,t1=None,n=420,nit=3):
    tt=np.geomspace(t0,t1 or t.max(),n); X,D,c=path(t,x,sig,order,tt); m=RHO*X*1e-4; Dm=RHO*D*1e-4; Dk=D            # D in um/ns=km/s, m in g/cm2
    k=tt>t.min(); Dr=Dref or np.mean(Dk[k]); g=1+r2D(Dr); mf=lambda s:0*s
    for it in range(nit):
        a,b=invert(tt,m,Dm,g,1/RHO,mf,noisy=True); q=np.isfinite(b)&(b>0); a,b=a[q],b[q]; u=np.r_[np.linspace(a[0]*.02,a[0],20)[:-1],a]; pp=np.r_[b[0]*np.linspace(.02,1,20)[:-1],b]; T,M=p2T(chain,u,pp); lu,lM=np.log(u),np.log(M); mf=lambda s:np.exp(np.interp(np.log(np.maximum(s,1e-9)),lu,lM))
    return a,T[19:]*100,b,M[19:],g,Dr,(tt,X,D)
if __name__=='__main__':
    G=np.arange(.3,1.45,.1); rng=np.random.default_rng(0); sets={'circles':(CI[:,0],CI[:,1],.5+0*CI[:,0]),'triangles':(TR[:,0],TR[:,1],1.3+0*TR[:,0])}; A=np.r_[CI,TR]; s=np.r_[.5+0*CI[:,0],1.3+0*TR[:,0]]; o=np.argsort(A[:,0]); sets['all']=(A[o,0],A[o,1],s[o]); out={}
    for n,(t,x,sg) in sets.items():
        for order in(1,2,3):
            if n=='triangles' and order>2: continue
            a,T,p,M,g,Dr,(tt,X,D)=reconstruct(t,x,sg,order); chi=np.sqrt(np.mean(((np.interp(t,tt,X)-x)/sg)**2)); f=lambda q:np.where(G<=a.max(),np.interp(G,a,q),np.nan)
            print('%-9s order %d chi %.2f gamma %.3f D(mean) %.1f known to %.2f ns | T(eV) at '%(n,order,chi,g,Dr,a.max()),dict(zip(np.round(G,1).tolist(),np.round(f(T),0).tolist()))); out[f'{n}_{order}']=dict(t=a.tolist(),T=T.tolist(),p=p.tolist())
    json.dump(out,open('/home/claude/w/nova/blind.json','w'))
