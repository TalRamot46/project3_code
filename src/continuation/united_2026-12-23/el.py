from ex import *; import pickle,sys,time
mat=sys.argv[1]; rho=float(sys.argv[2]); mref=float(sys.argv[3]); Tb=float(sys.argv[4]); taus=[float(v) for v in sys.argv[5].split(',')]
M=dict(MAT[mat]); F,f0,bs=seed(); xf,xs=1.33e-3,5.77e-3; 
if len(sys.argv)>6: xf,xs=float(sys.argv[6]),float(sys.argv[7])
out={}
for t in taus:
    w=time.time(); s=Ex(M,t,mref,rho,Tb); s.F,s.f0,s.bs=F,f0,bs
    try: s.solve(xf,xs)
    except Exception as e: print(t,'ERR',repr(e)[:150]); break
    F,f0,bs,xf,xs=s.F,s.f0,s.bs,s.xf,s.xs; r=s.res(); print('%s tau %.3f'%(mat,t),{k:round(float(v),4) for k,v in s.e.items()},'xf %.5g'%s.xf,{k:float('%.5g'%v) for k,v in r.items()},'%.0fs'%(time.time()-w),flush=True); out[t]=dict(o=s.o,F=s.F,res=r,e=s.e,xf=s.xf,xs=s.xs,foot=s.foot,S0=s.S0,Wt0=s.Wt0,f0=s.f0,bs=s.bs); pickle.dump(out,open(f'line_{mat}_{'dn' if min(taus)<0 else 'up'}.pkl','wb'))
