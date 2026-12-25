"""aluminum wedge: shock velocity against hohlraum temperature; transport and diffusion simulations with a binary EOS (r=0.3 ablated, r2(D) shocked from the Al Hugoniot)"""
import sys; sys.path[:0]=['/home/claude/w/one','/home/claude/w/uni']
import numpy as np; from rth2 import MAT,run
def up(D): return (D-6.511)/1.167
def r2D(D): return 2*(D/up(D)-1)
K=lambda T:(T/.178)**(1/.63); Li=lambda T:(T/.1579)**(1/.647); Ei=lambda T:(T/.184)**(1/.6)
if __name__=='__main__':
    dl=float(sys.argv[2]); mode=sys.argv[1]; res=[]
    for Tb in [float(v) for v in sys.argv[3].split(',')]:
        D=K(Tb)
        for it in range(2):
            M=dict(MAT['Al']); M['rho0']=2.7; t1=2.5; mm=6e-3*(Tb/2)**3*t1**.55; ms=2.7*6e-3*(Tb/2)**1.6*t1; d=run(M,'transport' if mode=='TR' else 'marshak',Ts=Tb,chi=1. if mode!='1T' else 1e4,t0=1e-5,t1=t1,mmin=1e-7*mm,mmax=max(2.5*mm,1.6*ms),dlm=dl,tout=np.geomspace(1e-2,t1,80),r2=r2D(D)); o=d['o']; t=o[:,0]; x=o[:,2]/2.7
            f=lambda q:np.polyfit(np.log(t[abs(np.log(t/q))<.2]),np.log(x[abs(np.log(t/q))<.2]),1); v={q:np.exp(np.polyval(f(q),np.log(q)))*f(q)[0]/q*1e4 for q in(.5,.8,1.,1.5,2.)}; av={q:np.interp(q,t,x)/q*1e4 for q in v}; D=v[1.]
        print(mode,'Tb %.2f r2 %.3f'%(Tb,r2D(D)),'D(t)',{k:round(float(a),1) for k,a in v.items()},'mean',{k:round(float(a),1) for k,a in av.items()},'eps(1ns) %.2f'%(np.interp(1,t,o[:,1])/np.interp(1,t,o[:,2])),'| Kauffman %.1f Li %.1f Eidmann %.1f'%(K(Tb),Li(Tb),Ei(Tb)),flush=True)
