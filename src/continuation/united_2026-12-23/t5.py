"""real Cu, Al benchmarks (Marshak bath): family pressure and front + target hydrodynamics with swept mass; against S8"""
import sys; sys.path[:0]=['/home/claude/w/thy','/home/claude/w/uni','/home/claude/w/fd/scripts']
import os; os.chdir('/home/claude/w/thy')
from p2theory import *; from tgt import target; import json,time; from p2lib import U
S=json.load(open(U+'stored.json')); KP=dict(Cu=(.39,.77),Al=(.257,.99))
def curves0(m,tr=True):
    L=get(m); M=L['M']; u=natural(M); D=L['depth']; Td=L['T']/D; dmx=1-L['D']['H'][-1][:,2]; cs=CubicSpline(np.log(Td),dmx)
    def p(t): t=np.asarray(t,float); H=(t/u['t'])**L['eta']; return L['Pf']*u['p']*(t/u['t'])**L['cp']*(1-(L['fam'](H) if tr else 0))
    def mf(t):
        t=np.asarray(t,float); H=(t/u['t'])**L['eta']; d=np.where(H<Td[0],1-(1-dmx[0])*(H/Td[0])**((L['hcm']-L['cm'])/L['eta']),np.where(H>Td[-1],dmx[-1]*Td[-1]/np.maximum(H,1e-9),cs(np.log(np.clip(H,Td[0],Td[-1]))))); return L['xf']*u['m']*(t/u['t'])**L['cm']*(1-(d if tr else 0))
    return L,p,mf
if __name__=='__main__':
    for m,s in(('Cu','cu'),('Al','al')):
        ts=np.array([.5,1,2,5,10,20]); k,PJ=KP[m]; r=MAT[m]['r']; sn=np.array([v[1] for v in S[s+'_sn8']])[:6]; ch=np.array([v[1] for v in S[s+'_chi1000']])[:6]; mx=1.5*ch[-1]
        for tr,ref,n in((False,ch,'diffusion vs 1T sim'),(True,sn,'transport vs S8')):
            L,p,mf=curves0(m,tr); w=time.time(); o=target(p,mf,MAT[m]['rho0'],0.,1+r,k,1-PJ,ts,t0=2e-3,msmax=mx); print(m,n,np.round(o[:,1]/ref,4),'%.0fs'%(time.time()-w),flush=True)
