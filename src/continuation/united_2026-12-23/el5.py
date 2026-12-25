from ex2 import *; import pickle,time
out={}
for mat,fn,t,rho,mref,Tb in(('Al','line_Al_dn.pkl',-.06,2.78,4e-4,1.25),('Al','line_Al_up.pkl',0.,2.78,4e-4,1.25),('Al','line_Al_up.pkl',.1,2.78,4e-4,1.25),('Cu','line_Cu_up.pkl',.1,8.96,1.25e-3,1.1067),('Al','line_Al_dn.pkl',-.03,2.78,4e-4,1.25),('Al','line_Al_up.pkl',.15,2.78,4e-4,1.25),('Cu','line_Cu_up.pkl',0.,8.96,1.25e-3,1.1067),('Cu','line_Cu_up.pkl',.06,8.96,1.25e-3,1.1067),('Cu','line_Cu_up.pkl',.03,8.96,1.25e-3,1.1067)):
    D=pickle.load(open(fn,'rb'))[t]; w=time.time(); s=Ex2(dict(MAT[mat]),t,mref,rho,Tb); s.F,s.f0,s.bs=D['F'],D['f0'],D['bs']
    try: s.solve(D['xf'],D['xs'])
    except Exception as e: print(mat,t,'ERR',repr(e)[:150],flush=True); continue
    r=s.res(); st,sl=s.slab(s.xf,s.xs,True); x=np.exp(sl[:,0])[::-1]; p=sl[::-1,4]; k=(x>1.05*r['mf'])&(x<1.25*r['mf']); pm=np.trapezoid(p[k],x[k])/(x[k][-1]-x[k][0]); r['pm']=pm; out[mat,t]=dict(o=s.o,F=s.F,res=r,e=s.e,xf=s.xf,xs=s.xs,foot=s.foot,S0=s.S0,Wt0=s.Wt0,f0=s.f0,bs=s.bs); pickle.dump(out,open('line2.pkl','wb')); print(mat,t,{q:float('%.5g'%v) for q,v in r.items()},'old',{q:float('%.5g'%D['res'][q]) for q in('mf','ms','p','L')},'%.0fs'%(time.time()-w),flush=True)
