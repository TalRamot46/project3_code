from alp import *; import sys
nm=sys.argv[1]; P,SH,ST=dict(Huo=(HUO,HUO_SHOTS,HUO_STEP),Li=(LI,LI_SHOTS,LI_STEP))[nm]; Tm=np.mean([s[0] for s in SH]); Dm=np.mean([s[1] for s in SH]); setdrive(P[:,0],P[:,1]/P[:,1].max()*Tm); M=dict(MAT['Al']); M['rho0']=2.7
for mode,chi in(('marshak',1e4),('marshak',1.),('transport',1.)):
    d=run(M,mode,Ts=1.,chi=chi,t0=2e-5,t1=1.6,mmin=1e-9,mmax=2.7*75e-4,dlm=.02,tout=np.linspace(.02,1.6,160),r2=r2D(Dm),fT=.3); o=d['o']; b=vel(d,ST)[1]; print(nm,mode,'chi',chi,'D %.2f'%vel(d,ST)[0],np.round(b,3),'eps %.3f'%np.interp(b[0],o[:,0],o[:,1]/o[:,2]),flush=True)
