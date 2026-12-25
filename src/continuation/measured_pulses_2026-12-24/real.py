"""arbitrary measured pulse: patched solution = diffusion on a wall at rest (dense) + piston; then the two corrections of the united theory. No coupled simulation, no transport simulation."""
from gsh import *; import rth3; from rth3 import run,setdrive
def abl(m,t,T,t1=1.7,dl=.025,mode='marshak',chi=1e4,fac=40.,rho=None):
    setdrive(t,T); M=dict(MAT[m]); M['rho0']*=fac; tm=float(np.max(T)); d=run(M,mode,Ts=1.,chi=chi,t0=2e-5,t1=t1,mmin=1e-9,mmax=.55*np.sqrt(fac/1000.)*(tm/1.6)**1.6,dlm=dl,tout=np.geomspace(1e-3,t1,140),fT=.3); return d['o'],d
def levels2(m,t,T,step,rho0,Dm,k=.257,PJ=.99,r2=None):
    fn='dense_%s_%.4f_%.4f.npy'%(m,np.max(T),T[0]); hit=os.path.exists('/home/claude/w/exp/'+fn); o=np.load('/home/claude/w/exp/'+fn) if hit else abl(m,t,T)[0]; np.save('/home/claude/w/exp/'+fn,o); o=o[np.isfinite(o[:,3])]; tt=o[:,0]; Tb=np.interp(tt,t,T); r2=r2D(Dm) if r2 is None else r2; r=MAT[m]['r']; sg=lambda y,n=9:np.exp(np.convolve(np.pad(np.log(y),n//2,mode='edge'),np.ones(n)/n,'valid'))
    print('dense run eps at 1 ns %.3f'%np.interp(1.,tt,o[:,1]/o[:,2]),flush=True); p=o[:,3]; mf=o[:,1]; G0,G2=get(m),get(m,.2)
    # surface temperature and local depth from the similarity relation at the local drive: solve T0 from Tb and mf
    Ts=o[:,5]; tau=np.gradient(np.log(sg(Ts)),np.log(tt)); tl=np.clip(np.interp(np.log(tt),np.log(tt),tau),0,.2); q=np.array([a/natural(MAT[m],b)['t'] for a,b in zip(tt,Ts)]); H=q**G0['eta']; dep=G0['depth']+(G2['depth']-G0['depth'])*tl/.2; TT=H*dep
    w=tl/.2; ph=(1-w)*G0['fam'](TT/G0['depth'])+w*G2['fam'](TT/G2['depth']); phi=lambda s:np.interp(np.log(s),np.log(tt),ph); P=lambda s:np.exp(np.interp(np.log(s),np.log(tt),np.log(p))); F=lambda s:np.exp(np.interp(np.log(s),np.log(tt),np.log(mf)))
    a=float(np.log(P(.8)/P(.2))/np.log(4)); out={}
    dmd=lambda G,x:np.interp(np.log(x),np.log(G['T']),G['dm']); dm=(1-w)*dmd(G0,TT)+w*dmd(G2,TT); DM=lambda s:np.interp(np.log(s),np.log(tt),dm)
    for n,(pp,mm,mv) in dict(p1=(P,F,False),tr=(lambda s:P(s)*(1-phi(s)),F,False),eps=(P,F,True),both=(lambda s:P(s)*(1-phi(s)),lambda s:F(s)*(1-DM(s)),True)).items():
        v,b,oo=shockvel(pp,mm,step,rho0,r2,k,PJ,r,a,mv,tend=1.65); out[n]=(v,b,float(np.interp(b[0],oo[:,0],oo[:,6]/oo[:,1])))
    return out,(tt,Ts,TT,ph,p,mf)
if __name__=='__main__':
    for nm,P,SH,ST in(('Huo',X.HUO,X.HUO_SHOTS,X.HUO_STEP),('Li',X.LI,X.LI_SHOTS,X.LI_STEP)):
        if nm!=sys.argv[1]: continue
        Tm=np.mean([s[0] for s in SH]); Dm=np.mean([s[1] for s in SH])
        for fT in(1.,):
            o,q=levels2('Al',P[:,0],P[:,1]/P[:,1].max()*Tm*fT,ST,2.7,Dm); print(nm,'T x%.2f'%fT,'measured %.2f'%Dm,{a:round(b[0],2) for a,b in o.items()},{a:np.round(b[1],2).tolist() for a,b in o.items() if a in('p1','both')},'eps %.2f'%o['both'][2],'depth, phi at .3,.6,1 ns',[np.round(np.interp([.3,.6,1.],q[0],q[i]),3).tolist() for i in(2,3)],flush=True)
