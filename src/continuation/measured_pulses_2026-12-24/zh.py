import sys; sys.path[:0]=['/home/claude/w/exp']
from data import *; from rth3 import run,setdrive; G=1e-18
C8=dict(f=21.17e13*G,b=1.06,mu=.06,k0=2818.1,al=2.79,lam=.81)
def go(r,rho=.16,sc=1.,mode='transport',dl=.01,t1=2.5,k=1.):
    setdrive(ZH[:,0],ZH[:,1]*sc); M={**C8,'r':r,'rho0':rho}; M['k0']*=k; tp=np.linspace(.1,t1,49); d=run(M,mode,Ts=1.,t0=2e-5,t1=t1,mmin=1e-8,mmax=rho*.045,dlm=dl,tprof=tp,tout=tp); o=[]
    for i,t in enumerate(tp):
        p=d['prof'][i]; m,rh,P,u,Te,Tr,x=[p[:,j] for j in(0,1,2,3,4,5,7)]; Tb=np.interp(t,ZH[:,0],ZH[:,1])*sc
        F=Te**4; ih=np.where(F>.5*F.max())[0][-1]; ihT=np.where(Te>.5*Te.max())[0][-1]; js=np.where(np.abs(u)>.05*np.abs(u[ih:]).max())[0][-1]; o.append((t,x[ih]*1e4,x[ihT]*1e4,x[js]*1e4,rh[max(ihT-2,0):].max()/rho,m[ihT]/m[js]))
    return np.array(o),d
if __name__=='__main__':
    for lab,kw in(('r .3',dict(r=.3)),('r .5',dict(r=.5)),('r .5 T155',dict(r=.5,sc=1.55/1.73)),('r .5 marshak',dict(r=.5,mode='marshak')),('r .5 rho+10%',dict(r=.5,rho=.176))):
        o,d=go(**kw); np.save('zh_'+lab.replace(' ','_').replace('%','')+'.npy',o); ds=np.interp(ZS[:,0],o[:,0],o[:,3])-ZS[:,1]; di=np.interp(ZI[:,0],o[:,0],o[:,1])-ZI[:,1]
        print(lab,'st',d['st'],'%.0fs'%d['wall'],'| shock-exp um: mean %.1f rms %.1f (late t>1.6: %.1f)'%(ds.mean(),np.sqrt((ds**2).mean()),ds[ZS[:,0]>1.6].mean()),'| heat front rel dev %.2f'%np.mean(np.interp(ZI[:,0],o[:,0],o[:,1])/ZI[:,1]-1)); print(np.round(o[[4,8,12,18,24,30,38,46]],2),flush=True)
