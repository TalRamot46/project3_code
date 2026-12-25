import sys; from rth import *
# frozen optical depth: kappa ~ 1/m, constant drive, uniform dense wall. equilibrium diffusion vs transport, same material exponents
mat=sys.argv[1]; Ls=[float(x) for x in sys.argv[2].split(',')]; dl=float(sys.argv[3]); M=dict(MAT[mat]); M['rho0']*=5
a=1.3718e-8; c=29.9792458; R=[]
base={'Au':1.0e-3,'Cu':1.25e-3,'Al':1.38e-3}[mat]
def go(mode,mref,B=0.,chi=1.):
    t0,t1=1e-5,3e-3; d=run(M,mode,Bb=B,etab=0.,n=1.,mref=mref,t0=t0,t1=t1,mmin=1e-10,mmax=45*t1*1e-3*2.6*(1.7 if mat!='Cu' else 2.),dlm=dl,tout=np.geomspace(1e-4,t1,24),chi=chi); o=d['o']; z=o[:,0]>1e-3; return d['st'],o[z,1:].mean(0)/np.r_[1,1,np.ones(9)],np.mean(o[z,1]/o[z,0]),np.mean(o[z,2]/o[z,0]),np.mean(o[z,3]),o[-1]
for L in Ls:
    mref=base*L/{'Au':8.8,'Cu':2.95,'Al':1.96}[mat]*1.0
    s,_,mh,ms,pf,o=go('dirichlet',mref,chi=1e3); F=o[7]; B=2*F/(c*a); s2,_,mh2,ms2,pf2,o2=go('transport',mref,B=B); s3,_,mh3,ms3,pf3,o3=go('marshak',mref,B=B)
    R.append((mref,o[4],B,mh2/mh,ms2/ms,pf2/pf,mh3/mh,ms3/ms,pf3/pf)); print(mat,'mref %.3g depth(eq) %.3f B %.3f | TR/eq: mh %.4f ms %.4f pf %.4f | 2T/eq: mh %.4f ms %.4f pf %.4f'%R[-1],s,s2,s3,flush=True)
np.save(f'runs/froz_{mat}_{sys.argv[4] if len(sys.argv)>4 else ""}.npy',np.array(R))
