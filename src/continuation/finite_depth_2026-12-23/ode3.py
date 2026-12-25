"""Exact x/t solution with the corona (xi < y1*xf) on its slow manifold.  There the flow is an almost isothermal expansion: P/(xi^2 V)=X=1/(1-d), d=mu-beta*dlnT/dlnxi*(1-d/2),
so V and P follow algebraically from T, and only F and fE are integrated.  The direct shot (ode.c) is used for xi > y1*xf and has at most jumps ~1e-6 on the separatrix."""
from ode1 import *
import ode1
class S3(S):
    y1=.02; ytail=1e-10
    def cont(s,xf,o):
        xm=s.xm; s.xm=.006; o=S.cont(s,xf,o,brk=(.6,.4,.25,.15,.1,.07,.05,.035,.025)); s.xm=xm; T_,Y_=o.t,o.y; k=np.where(T_>np.log(xf*s.y1))[0][-1]+1; T_,Y_=T_[:k],Y_[:,:k]; zt,Yt=s.tail(T_[-1],Y_[3,-1],Y_[4,-1],np.log(xf*s.ytail)); s.mis=Yt[0,0]/Y_[0,-1]-1,Yt[2,0]/Y_[2,-1]-1
        Yt[1]+=Y_[1,-1]; o.t=np.r_[T_,zt[1:]]; o.y=np.c_[Y_,Yt[:,1:]]; o.last=o.y[:,-1]; return o
    def crit(s,xf,lo,hi):
        xm=s.xm; s.xm=.006
        try: return S.crit(s,xf,lo,hi)
        finally: s.xm=xm
    def tail(s,z0,F,W,z1,n=1500):
        M=s.M; f,b,mu,r,al,lam=[M[k] for k in('f','b','mu','r','al','lam')]; K0=M['k0']*s.mref; zf,ff=s.fs[0]+np.log(s.xf_),s.fs[1]; z=np.linspace(z0,z1,n); h=z[1]-z[0]
        def st(z,F,W):
            x=np.exp(z); fe=np.interp(z,zf,ff); dlf=(np.interp(z+.02,zf,ff)-np.interp(z-.02,zf,ff))/.04/fe; E=W/fe; T=(E/a)**.25; d=mu; g=0.
            for _ in range(12):
                X=1/(1-d); V=(r*f*T**b/(X*x*x))**(1/(2-mu)); K=K0*T**-al*V**-lam; tp=.25*(-K*F/(c*W)-dlf)-.25*g*(1-lam)/(1-g); dn=mu-b*tp*(1-d/2); P=X*x*x*V; vp=-2/(2-dn); pp=-(1-dn)*vp; Q=-x*P*V*((pp+vp)/r+vp); g=min(Q/(c*K*E),.5); T=(E*(1-g)/a)**.25; d=.5*d+.5*dn
            return V,P,K,Q,T,vp
        out=[];Uu=0.
        for i,zz in enumerate(z):
            V,P,K,Q,T,vp=st(zz,F,W); out.append((V,Uu,P,F,W))
            if i==n-1: break
            k1=(-Q,-K*F/c); _,_,K2,Q2,_,vp2=st(zz+h/2,F+h/2*k1[0],W+h/2*k1[1]); k2=(-Q2,-K2*(F+h/2*k1[0])/c); V2=st(zz+h/2,F+h/2*k2[0],W+h/2*k2[1])[0]; Uu+=-h*np.exp(zz+h/2)*V2*vp2; F+=h*k2[0]; W+=h*k2[1]
        return z,np.array(out).T
    def solve(s,xf,D,tol=1e-8):
        s.xf_=xf; w=.03; D0,o=s.crit(xf,D*(1-w),D*(1+w)); f0=s.bc(o); x1=xf*(1+(.2*f0 if abs(f0)>5e-3 else 1e-3*(1 if f0>=0 else -1))); s.xf_=x1; D1,o=s.crit(x1,D0*.98,D0*1.02); f1=s.bc(o)
        for _ in range(12):
            if abs(f1)<tol or f1==f0: break
            x2=x1-f1*(x1-xf)/(f1-f0); xf,f0=x1,f1; x1=x2; s.xf_=x1; w=min(.02,3*abs(x1/xf-1)+1e-6); D1,o=s.crit(x1,D1*(1-w),D1*(1+w)); f1=s.bc(o)
        s.xf,s.D,s.o,s.err=x1,D1,o,f1; return s
if __name__=='__main__':
    mat,mref,rho0,B=sys.argv[1],*map(float,sys.argv[2:5]); xf,ms=float(sys.argv[5]),float(sys.argv[6]); M=dict(MAT[mat]);M['rho0']=rho0; s=S3(M,mref,(1+B)**.25); s.rt=1e-9; D=ms/rho0; yc=.995
    if len(sys.argv)>7:
        e=np.load(sys.argv[7]); z=np.log(e['xi'][::-1]/float(e['xf'])); zz,i=np.unique(z,return_index=True); s.fs=(zz,e['f'][::-1][i]); s.fsurf=s.fs[1][0]
    for it in range(12):
        t=time.time(); s.solve(xf,D,tol=1e-7); d=abs(s.xf/xf-1)+abs(s.D/D-1); xf,D=s.xf,s.D; print('it',it,'xf %.7g ms/t %.7g err %.1e bs %.5f mismatch V %.1e P %.1e'%(xf,D*rho0,s.err,s.bs,*s.mis),'jumps',['%.0e'%j for j in s.jump],'%.0fs'%(time.time()-t),flush=True)
        if d<1e-5: break
        zz,f,bs=s.sweep(); k_=zz<np.log(yc); s.fs=(zz[k_],f[k_]); s.bs=bs; s.fsurf=f[0]
    z=s.o.t; Y=s.o.y; T=s.T(Y[2],Y[0]); f=np.interp(z-np.log(s.xf),*s.fs); Tr=(Y[4]/f/a)**.25; i3=np.where(T>.3)[0][0]; h=np.exp(np.interp(.3,T[i3-1:i3+1],z[i3-1:i3+1])); K=M['k0']*T**-M['al']*Y[0]**-M['lam']*mref
    x=np.exp(z)[::-1]; V0,up,pp=s.foot(s.D); en=(Y[2]*Y[0]/M['r']+.5*Y[1]**2)[::-1]; xs=rho0*s.D; et=np.trapezoid(en,x)+(xs-s.xf)*(pp*V0/M['r']+.5*up**2); mo=np.trapezoid(Y[1][::-1],x)+(xs-s.xf)*up
    print('ok exact3: m_h/t %.6g m_s/t %.6g p+ %.6g T0 %.4f L %.4f'%(h,xs,pp*1e6,T[-1],np.trapezoid(K[::-1][T[::-1]>.3],z[::-1][T[::-1]>.3])),'F0/E-1 %.1e mom %.1e'%(Y[3,-1]/et-1,mo/pp),flush=True)
    np.savez(f'runs/ex3_{mat}_{mref:g}_{rho0:g}_{B:g}.npz',xi=np.exp(z),V=Y[0],U=Y[1],P=Y[2],F=Y[3],T=T,Tr=Tr,f=f,ms=xs,mh=h,xf=s.xf,D=s.D)
