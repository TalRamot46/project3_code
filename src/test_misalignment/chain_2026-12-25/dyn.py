"""time-dependent one-zone model of the ablated layer (dense wall): mass, thickness, matter temperature; all as ratios to the 1T solution"""
from onezone import *
from scipy.integrate import solve_ivp
def run(s,Gb,x0=.02,x1=400,mode='J'):
    P=s.P;be,al,la,mu,r,tau=P['be'],P['al'],P['la'],P['mu'],s.r,P['tau'];q=-2*s.eta
    nm=-s.cm;nv=-s.cv;nX=nm+nv;ne=be*tau+mu*nv;nE=nm+ne;ts=s.ts;w3=4*(mu+r)/be
    def alg(L,th,lm,lX):
        x=x0*np.exp(q*L);v=np.exp(lX-lm);B=bathB(s,s.time_of(x))
        k=th**al*v**la;g=k/np.exp(lm)                       # sigma = (thr4) g   (gradient over the layer)
        r4=(1+B)/(1+B*g);sig=r4*g;c=np.sqrt(th**be*v**mu)
        dX=nX*(c/np.exp(lX)-1)
        return x,v,k,r4,sig,c,dX
    def rhs(L,z):
        lt,lm,lX=z;th=np.exp(lt);x,v,k,r4,sig,c,dX=alg(L,th,lm,lX)
        H=(r4-th**4)*x/(k*th**be*v**mu)                     # needed bracket = G + 4 dlnT + w3 dlnv
        E=np.exp(lm)*th**be*v**mu; dE=nE*(sig/E-1)          # = dlm + be dlt + mu (dX-dlm)
        # unknown dlt,dlm : 4 dlt - w3 dlm = H-G-w3 dX ;  be dlt + (1-mu) dlm = dE - mu dX
        A=np.array([[4,-w3],[be,1-mu]]);d=np.linalg.solve(A,[H-Gb-w3*dX,dE-mu*dX])
        return [d[0],d[1],dX]
    L1=np.log(x1/x0)/q
    # start: quasi-steady values
    z0=np.log([.6,1.3,.8]); 
    S=solve_ivp(rhs,[0,L1],z0,method='BDF',rtol=1e-8,atol=1e-10,dense_output=True)
    def out(x):
        L=np.log(x/x0)/q;z=S.sol(L);th=np.exp(z[0]);x_,v,k,r4,sig,c,dX=alg(L,th,z[1],z[2]);d=rhs(L,z)
        dc=.5*(be*d[0]+mu*(dX-d[1])); J=np.exp(z[1])*c; pJ=J*(1+(d[1]+dc)/(1+ts)); pe=th**be*v**(mu-1)
        return 1-pJ,1-pe,1-th,r4**.25-1,np.exp(z[1])-1,1-J
    return out
if __name__=='__main__':
    R=pickle.load(open('phi_runs.pkl','rb'))
    for i in (1,3,2,5,6):
        s=pv.Solution(i);r=R[i];print('Test',i,'x',r['x']);print('  run phi',np.round(100*r['phi'],1),'\n  run mf ',np.round(100*r['mf'],1))
        for Gb in (s.G(.05),):
            f=run(s,Gb);o=np.array([f(x) for x in r['x']])*100
            for n,c in zip(('phi J','phi eos','1-Tm','Tr-1','mf-1','dJ/J'),o.T): print('  G=%.2f %-8s'%(Gb,n),np.round(c,1))
