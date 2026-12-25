"""the same with hydrodynamics of the slab instead of the ODE; start by the criterion df/dt = sqrt(B p); shock mass divided by the exact patched one"""
from sixb import *; from tgt import target; from bench6 import rows; import paper_validity as pv, time
def hyd(i,tr,ts,k,PJ,t0,d):
    m,tau=ML[i]; om=OM[i]; L,p,mf=pm(m,tau,tr); r=L['M']['r']; rho0=19.32 if m=='Au' else L['M']['rho0']; mx=1.35*pv.Solution(i).ms(ts[-1]); return target(p,mf,rho0,om,1+r,k,1-PJ,ts,t0=t0,msmax=mx,dlm=d)[:,1]
def job(i):
    r=rows(i); ts=r[:,0]; ts=ts[ts<=2.01]; r=r[:ts.size]; _,t0=solve(i,True,ts); _,t1=solve(i,False,ts); t0=max(t0,2e-6 if i==3 else 1e-6); t1=max(t1,2e-6 if i==3 else 1e-6); o=[]; P=pv.Solution(i).ms(ts)
    for nm,tr,k,PJ,tt in(('full',True,*KPT[i],t0),('kin',True,0.,1.,t0),('1T',False,*KPT[i],t1)):
        try: w=time.time(); a=[hyd(i,tr,ts,k,PJ,tt,d) for d in(.016,.008)]; o.append((2*a[1]-a[0])/P)
        except AssertionError as e: o.append(ts*np.nan)
    print('Test %d start %.2g/%.2g'%(i,t0,t1),'t',np.round(ts,1)); print('   old family',np.round(r[:,6],3)); print('   hydro, full p+',np.round(r[:,3]*o[0],3),' kinematics',np.round(r[:,3]*o[1],3),'| 1T/patched',np.round(o[2],3),'%.0fs'%(time.time()-w),flush=True)
if __name__=='__main__':
    for i in map(int,sys.argv[1:]): job(i)
