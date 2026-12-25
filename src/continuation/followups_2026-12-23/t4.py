from recalc import *; import first_order_front as FF, time
LAB=dict(test1='test1_full',test2='test2_full',test3='test3_smooth',test4='test4_full',test5='test5_full',test6='test6_full')
def fp_of(te,x0=1e-14,ymin=1e-3):
    b=M.load_test(te); d=np.load(P3/f'results/patching_poc/separatrix_{LAB[te]}.npz',allow_pickle=True); k=[x for x in d if x.lower() in('xif','xi_f','xsi_f')][0]; p=[x for x in d if x.lower() in('pf','p_f')][0]
    f=FF.FrontProblem(b.h).use_exact(float(d[k]),float(d[p]),x0=x0,ymin=ymin); f.exactP=float(d[p]); return b,f
if __name__=='__main__':
    for te in ('test1','test4','test5','test6'):
        t=time.time(); b,f=fp_of(te); c=M.constants(b)
        print(te,'Pf rebisected %.8f exact %.8f'%(f.Pf,f.exactP),'t',round(time.time()-t,1))
        # exact identity: time translation, shift=-1, delta=a_m, dP=a_p Pf, no source -> F1 = a_F F0
        x0=1e-14; Y0=f.front0(f.xif,f.Pf,x0); am=-f.c; as_=f.ap+f.av+am-1
        I=f.front1(Y0,-1.0,am,f.ap*f.Pf)
        def g(xi,Y): y0p=f.d0(xi,Y[:4]); return np.concatenate([y0p,f.d1(xi,Y[:4],y0p,Y[4:8],-1.0,am,0.0)])
        for ym in(.5,.1,.02,.005):
            s1,s2=f.march(g,np.concatenate([Y0,I]),f.xif,x0,ym,rtol=1e-11); Y=s2.y[:,-1]; r=Y[4:8]/Y[:4]
            print('   new, y=%.3f'%ym,'F1/F0 =',np.round(r,6),'exact',np.round([f.av,f.au,f.ap,as_],6))
        # same identity in the old formulation: F1 = a_F F0 - a_m xi F0'  = a_m*h_xi*xi_f ... + a_p Pf h_P
        o=b.ode; sol=o.integrate(b.h.xsi_f,b.h.Pf,-1.0,src=0.0)
        for y in(.5,.1,.02):
            Y=sol.sol(y*b.h.xsi_f); y0,hx,hp=Y[:4],Y[8:12],Y[12:16]; ex=np.array([f.av,f.au,f.ap,as_])*y0+o.c*y*b.h.xsi_f*o.d0(y*b.h.xsi_f,y0); got=am*b.h.xsi_f*hx+f.ap*b.h.Pf*hp
            print('   old, y=%.3f'%y,'got/exact =',np.round(got/ex,4))
