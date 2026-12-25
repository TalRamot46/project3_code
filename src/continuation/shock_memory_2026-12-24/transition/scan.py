from crit import *; import pickle,sys
sys.path[:0]=['/home/claude/w/exp']; from rth3 import MAT as MX
F['Au']={k:MX['Au'][k] for k in('f','b','mu','k0','al','lam')}; F['Al']={k:MX['Al'][k] for k in('f','b','mu','k0','al','lam')}
et=lambda M,s:M*M/2*(1+s*np.sqrt(np.maximum(1-4/M**2,0)))
out={}
for mat,r,rho,T,ks in eval(sys.argv[1]):
    for k in ks:
        R,d=one(k,r,rho=rho,T=T,dl=.01,t1=.5,mat=mat); q=R[-1]; out[mat,r,k]=R; print('%s r %.2f k %.4g st %d M %.3f comp %.3f max %.3f mh/ms %.3f | weak %.2f strong %.2f | M(t) %s'%(mat,r,k,d['st'],q[2],q[3],q[4],q[5],et(q[2],-1),et(q[2],1),np.round(R[:,2],2)),flush=True); pickle.dump(out,open(sys.argv[2],'wb'))
