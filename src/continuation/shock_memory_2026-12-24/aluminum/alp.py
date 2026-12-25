import sys; sys.path[:0]=['/home/claude/w/exp']
from data import *; from rth3 import MAT,run,setdrive
def r2D(D): return 2*(D*1.167/(D-6.511)-1)
def al(P,Tpk,D,mode='transport',dl=.02,t1=1.5,const=None,r2=None,k=1.):
    if const: setdrive([0,1],[const,const])
    else: setdrive(P[:,0],P[:,1]/P[:,1].max()*Tpk)
    M=dict(MAT['Al']); M['rho0']=2.7; M['k0']*=k; d=run(M,mode,Ts=1.,chi=1.,t0=2e-5,t1=t1,mmin=1e-9,mmax=2.7*75e-4,dlm=dl,tout=np.linspace(.02,t1,150),r2=r2D(D) if r2 is None else r2,fT=.3); return d
def vel(d,st): o=d['o']; x=o[:,2]/2.7*1e4; t=[float(np.interp(s,x,o[:,0])) for s in st]; return (st[1]-st[0])/(t[1]-t[0]),t
if __name__=='__main__':
    for nm,P,SH,ST in(('Huo',HUO,HUO_SHOTS,HUO_STEP),('Li',LI,LI_SHOTS,LI_STEP)):
        Tm=np.mean([s[0] for s in SH]); Dm=np.mean([s[1] for s in SH]); print(nm,'mean T %.3f D %.2f'%(Tm,Dm))
        for mode in('transport','marshak'):
            r={}
            for f in(.97,1.,1.03): d=al(P,Tm*f,Dm,mode); r[f]=vel(d,ST)[0]; 
            print('  ',mode,'pulse: D %.2f (T-3%% %.2f, T+3%% %.2f)'%(r[1.],r[.97],r[1.03]),'breakouts',np.round(vel(al(P,Tm,Dm,mode),ST)[1],3),flush=True)
        d=al(P,Tm,Dm,const=Tm); print('   constant T transport D %.2f'%vel(d,ST)[0],np.round(vel(d,ST)[1],3),'| power',np.polyfit(np.log([.97,1,1.03]),np.log([r[.97],r[1.],r[1.03]]),1)[0],flush=True)
