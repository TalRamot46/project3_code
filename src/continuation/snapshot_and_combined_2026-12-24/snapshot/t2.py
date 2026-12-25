"""real EOS: aluminum, Mie-Grueneisen; units g/cm3, km/s, GPa, um, ns:  m in g/cm3*um ; p[GPa]=rho*D*u ; m/t = rho*D [g/cc um/ns]"""
from snapinv import *; from hyd import run; from t1 import PUL,ms_est; import time
AL=(5.35,1.34,2.0); R0=2.70
def al(p,T,eos_true=AL,f=.05,N=3000,cut=.965):
    t=np.linspace(0,T,20001)[1:]; J=np.cumsum(np.cumsum(p(t)))[-1]*t[0]**2; e=np.sqrt(2*R0*1.55*J)*1.15
    q=run(p,T,e*1.15,mg=eos_true,rho0=R0,N=N,mrec=[f*e*.85]); s=q['ms'][-1]; w=(q['m']>f*e*.85*.9999)&(q['m']<cut*s); return q,s,w,f*e*.85
def report(n,q,s,w,mst,p,T,eos,tag=''):
    sn=(q['m'][w],q['rho'][w],q['p'][w]); m,t,Dd=path(eos,*sn,T,s); a,b=drive(eos,m,t,Dd,*sn,n=300,mstar=mst); tr=np.interp(a,q['t'],q['rec'][:,0]); K=a>1.2*t[0]; e=b[K]/tr[K]-1
    k=q['t']>1.3*t[0]; pe=np.interp(q['t'],t,m)/q['ms']-1
    print('%-10s %-16s shock pressure %.0f-%.0f GPa | path from %.3f T rms %.2f%% | drive to %.3f T rms %.2f%% max %.1f%%'%(n,tag,eos.hug(m,Dd)[0].min(),eos.hug(m,Dd)[0].max(),t[0]/T,100*np.sqrt(np.mean(pe[k]**2)),a.max()/T,100*np.sqrt(np.mean(e**2)),100*abs(e).max()),flush=True)
if __name__=='__main__':
    T=10.
    for P0 in(500.,2000.):          # GPa
        for n in('constant','dip','fall','late drop','ramp'):
            p=lambda t,n=n:P0*PUL[n](t/T); q,s,w,mst=al(p,T); report(n,q,s,w,mst,p,T,MG(*AL,R0),'P0=%g GPa'%P0)
    P0=1000.; p=lambda t:P0*PUL['dip'](t/T); q,s,w,mst=al(p,T)
    for tag,E in(('exact EOS',AL),('Gamma +25%',(5.35,1.34,2.5)),('Gamma -25%',(5.35,1.34,1.5)),('s +2%',(5.35,1.367,2.)),('s -2%',(5.35,1.313,2.))): report('dip',q,s,w,mst,p,T,MG(*E,R0),tag)
