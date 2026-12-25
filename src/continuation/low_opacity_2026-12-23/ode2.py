from ode1 import *
mat,mref,rho0,B=sys.argv[1],*map(float,sys.argv[2:5]); xm=float(sys.argv[5]); fn=sys.argv[6]
M=dict(MAT[mat]);M['rho0']=rho0; d=np.load(fn); k=len(d['tp'])-1; t=d['tp'][k]; p=d['prof'][k]; o=d['o'][-1]; z=np.log(p[:,0]/t); ok=p[:,2]>0; ok&=p[:,0]<1.15*o[1]
s=S(M,mref,(1+B)**.25,ximin=xm); s.fs=(z[ok]-np.log(o[1]/o[0]*1.003),p[ok,6]); s.bs=(.25*c*s.Tb4-o[7])/(c*o[6]); s.fsurf=p[0,6]; s.rt=1e-9
xf,D=o[1]/o[0]*1.003,o[2]/o[0]/rho0*1.005
for it in range(7):
    s.solve(xf,D,tol=1e-6); xo,Do=xf,D; xf,D=s.xf,s.D; print('it',it,'xf %.7g ms/t %.7g err %.1e bs %.5f'%(xf,D*rho0,s.err,s.bs),flush=True)
    if abs(xf/xo-1)<2e-5 and abs(D/Do-1)<2e-5: break
    zz,f,bs=s.sweep(); yc=float(sys.argv[7]) if len(sys.argv)>7 else .995; k_=zz<np.log(yc); s.fs=(zz[k_],f[k_]); s.bs=bs; s.fsurf=f[0]
z=s.o.t; Y=s.o.y; T=s.T(Y[2],Y[0]); f=np.interp(z-np.log(s.xf),*s.fs); Tr=(Y[4]/f/a)**.25; i3=np.where(T>.3)[0][0]; h=np.exp(np.interp(.3,T[i3-1:i3+1],z[i3-1:i3+1])); K=M['k0']*T**-M['al']*Y[0]**-M['lam']*mref
print('ok exact: m_h/t %.6g m_s/t %.6g p+ %.6g T0 %.4f Es %.4f F0 %.5g L %.4f'%(h,rho0*s.D,s.foot(s.D)[2]*1e6,T[-1],Y[4,-1]/s.fsurf/a,Y[3,-1],np.trapezoid(K[::-1][T[::-1]>.3],z[::-1][T[::-1]>.3])))
np.savez(f'runs/exact_{mat}_{mref:g}_{rho0:g}_{B:g}.npz',xi=np.exp(z),V=Y[0],U=Y[1],P=Y[2],F=Y[3],T=T,Tr=Tr,f=f,ms=rho0*s.D,mh=h,xf=s.xf,D=s.D)
