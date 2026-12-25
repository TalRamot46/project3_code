import warnings; warnings.filterwarnings('ignore')
from blind import *; import time,hashlib
A=np.r_[CI,TR]; s=np.r_[.5+0*CI[:,0],1.3+0*TR[:,0]]; o=np.argsort(A[:,0]); t,x,sg=A[o,0],A[o,1],s[o]; G=np.round(np.arange(.25,1.41,.05),2); rng=np.random.default_rng(7)
def ev(*a,**k):
    r=reconstruct(*a,**k); return np.where(G<=r[0].max(),np.interp(G,r[0],r[1]),np.nan)
base=ev(t,x,sg,2); boot=[]
for k in range(120):
    i=np.sort(rng.integers(0,t.size,t.size)); 
    try: q=ev(t[i],x[i]+rng.normal(0,.5*sg[i]),sg[i],2,t1=t.max()); boot.append(q)
    except Exception: pass
B=np.array(boot); lo,hi=np.nanpercentile(B,16,axis=0),np.nanpercentile(B,84,axis=0)
sysd=dict(D50=ev(t,x,sg,2,Dref=50.),D70=ev(t,x,sg,2,Dref=70.),no_transport=ev(t,x,sg,2,chain=ch0),order1=ev(t,x,sg,1),order3=ev(t,x,sg,3))
print('t     ',G); print('T     ',np.round(base)); print('stat -',np.round(base-lo)); print('stat +',np.round(hi-base)); [print('%-13s'%k,np.round(v-base)) for k,v in sysd.items()]
d=dict(primary='all 23 points, ln x quadratic in ln t, measured Hugoniot, no adjusted parameter',frozen=time.strftime('%F %T'),t=G.tolist(),T=base.tolist(),lo=lo.tolist(),hi=hi.tolist(),sys={k:v.tolist() for k,v in sysd.items()}); j=json.dumps(d); open('/home/claude/w/nova/FROZEN_prediction.json','w').write(j); print('frozen',d['frozen'],'md5',hashlib.md5(j.encode()).hexdigest())
