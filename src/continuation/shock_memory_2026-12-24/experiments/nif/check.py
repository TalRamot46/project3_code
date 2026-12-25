import warnings; warnings.filterwarnings('ignore')
import numpy as np,json
from dante_nif import dante
N=('LF','HF','ASLF1','ASLF2','ASHF'); P=json.load(open('nif_final.json')); st=dict(LF=3.57,HF=7.78,ASLF1=5.55,ASLF2=5.53,ASHF=7.10)
R={}
for n in N:
    b=P[n]['base']; TG=np.array(P[n]['t']); lo,me,hi=[np.exp(np.array(b[k],float)) for k in('lo','med','hi')]; T=160*(me/2000)**(1/3.5); s=(np.log(hi)-np.log(lo))/7; d=dante(n,TG); h=(s<.075)&np.isfinite(d)&(TG>b['t0']+.35); R[n]=(TG[h],T[h],d[h],T,TG,b['t0'])
f=1.116; A=[];B=[];C=[]
for n in N:
    t,T,d=R[n][:3]; k=t<st[n]; e=np.log(T[k]*f/d[k]); c=np.log(d[k]); A.append(np.mean(e**2)); B.append(np.var(c)); 
    k2=~k; C.append(np.mean(np.log(T[k2]*f/d[k2])**2) if k2.any() else np.nan)
    print(n,'t0 %.2f'%R[n][5],'before: rms %.1f, best constant per shot %.1f, constant = later mean %.1f; after %.1f; share of heard before %.2f'%(100*A[-1]**.5,100*B[-1]**.5,100*np.sqrt(np.mean((c-np.log(d[~k]).mean())**2)) if (~k).any() else np.nan,100*C[-1]**.5,k.mean()))
print('all before: %.1f vs best constants %.1f'%(100*np.mean(A)**.5,100*np.mean(B)**.5))
# correlation in the early part, and matching matrix (shape + level, common factor)
print('match rms: rows=shock drive, cols=Dante'); 
for n in N:
    t,T,d,Tf,TG,t0=R[n]; print(n,[round(100*np.sqrt(np.nanmean((np.log(np.interp(t,TG,Tf)*f)-np.log(dante(m,t)))**2)),1) for m in N])
F=json.load(open('../nova/FROZEN_prediction.json')); import sys; sys.path[:0]=['../nova']; from drive_nova import TD
t=np.array(F['t']); y=np.array(F['T'],float); k=np.isfinite(y); D=np.interp(t,TD[:,0],TD[:,1]); print([(round(a,2),round(b),round(c),round(100*(b/c-1),1)) for a,b,c in zip(t[k],y[k],D[k])]); print('rms',100*np.sqrt(np.mean(np.log(y[k]/D[k])**2)))
