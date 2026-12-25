from a4 import *
def dbl(p,T,t0=1e-7,n=6000):
    t=np.geomspace(t0,T,n);q=p(t); I=np.r_[0,np.cumsum(.5*(q[1:]+q[:-1])*np.diff(t))]; return np.r_[0,np.cumsum(.5*(I[1:]+I[:-1])*np.diff(t))][-1],I[-1]
if __name__=='__main__':
    print('1. snow-plough law m_s^(2+nu) ~ double integral of p: absolute (solution) and extra lag 2T vs 1T, from the front pressures alone')
    for i,T in((1,2.),(2,2.),(3,2.),(5,2.),(6,2.),(1,20.),(5,50.),(6,50.)):
        s=pv.Solution(i);P=s.P;nu=P['om']/(1-P['om']);g=P['g'];pf=lambda t:s.psh*np.asarray(t)**s.ts;H={}
        for ph in('chi1000','2T'):
            t,m,p=hist(i,ph);H[ph]=I(t,p,pf)
        a,Ia=dbl(H['chi1000'],T);b,Ib=dbl(H['2T'],T);J,_=dbl(pf,T,1e-12)
        # rho0(m)=Cm^-nu ; m^(1+nu) mdot = (g+1)/2 C I
        C=P['rho0']*((1-P['om'])/P['rho0'])**(-P['om']/(1-P['om'])); ms=((2+nu)*(g+1)/2*C*J*1e-18)**(1/(2+nu))
        e=[pv.errors(s,path(i,ph),T)[0] for ph in('chi1000','2T')]
        print('  T%d %4g ns | law/solution m_s %.3f | impulse missing %.1f%% now | extra lag: law %.2f, run %.2f points'%(i,T,ms/s.ms(T),100*(1-Ib/Ia),100*(1-(b/a)**(1/(2+nu))),100*(e[1]-e[0])))
    print('2. hydro only, piston at m=0, T=2 ns')
    zero=lambda t:0*t
    for i in(3,1):
        s=pv.Solution(i);pf=lambda t:s.psh*np.asarray(t)**s.ts;t1=.1;g=s.P['g']
        I1=dbl(pf,t1,1e-9)[1]; w=.02;d=.15*I1/w   # missing impulse, given back between 0.1 and 0.12 ns
        A_=lambda t:pf(t)*np.where(np.asarray(t)<t1,.85,1.); B_=lambda t:A_(t)+np.where((np.asarray(t)>=t1)&(np.asarray(t)<t1+w),d,0.)
        ref=run(i,2.,zero,pf)
        for n,p in(('low pressure (0.85) before 0.1 ns',A_),('same, impulse given back at 0.1-0.12 ns',B_)):
            q=run(i,2.,zero,p);S=q[3]*np.maximum(q[2],1e-99)**-g/(ref[3]*np.maximum(ref[2],1e-99)**-g);m=q[1]/s.ms(2.);m1=s.ms(t1)/s.ms(2.);w1=(m>.05*m1)&(m<.7*m1);w2=(m>1.6*m1)&(m<.9)
            r=q[2]/ref[2];print('  T%d %-42s lag %+.2f points | matter shocked before 0.1 ns: Sigma %.3f, rho %.3f, p %.3f | later matter Sigma %.3f'%(i,n,100*(q[0]-ref[0]),np.median(S[w1]),np.median(r[w1]),np.median((q[3]/ref[3])[w1]),np.median(S[w2])))
        # change the entropy only: exact state at 0.1 ns on the same mesh, density of the shocked matter x1.17 at the same p and u
        N0_=2000;ms2=s.ms(2.);M=np.arange(0,1.12*ms2,ms2/N0_*.5);n=len(M)-1;rho,pr,u=(np.zeros(n) for _ in range(3));res=np.zeros(2);lt=np.linspace(np.log(1e-7),np.log(t1),900)
        L.hy(n,M,s.P['rho0'],s.P['om'],g,1e-16,t1*1e-9,900,lt[0]+np.log(1e-9),lt[1]-lt[0],np.full(900,np.log(1e-14)),np.log(pf(np.exp(lt))),.3,1.,.1,rho,pr,u,res)
        out=[]
        for f in(1.,1.17):
            mc=.5*(M[1:]+M[:-1]);sh=mc<.93*s.ms(t1);r2=np.where(sh,rho*f,rho);x=np.r_[0,np.cumsum(np.diff(M)/r2)];rr,pp,rs=np.zeros(n),np.zeros(n),np.zeros(2);uu=np.r_[u,0.]
            l2=np.linspace(np.log(t1),np.log(2.),900);LS.hs(n,M,x,uu,np.maximum(pr,1e-3),g,t1*1e-9,2e-9,900,l2[0]+np.log(1e-9),l2[1]-l2[0],np.full(900,np.log(1e-14)),np.log(pf(np.exp(l2))),.3,1.,.1,rr,pp,rs)
            h=.5*np.median(pp[(mc>.6*ms2)&(mc<.8*ms2)]);j=np.where(pp>h)[0][-1];out.append((np.interp(h,[pp[j+1],pp[j]],[mc[j+1],mc[j]])/ms2,rr,pp))
        w1=(mc>.05*s.ms(t1))&(mc<.7*s.ms(t1));print('  T%d entropy lowered by hand at 0.1 ns, same p and u: lag %+.2f points | rho at 2 ns %.3f, p %.3f'%(i,100*(out[0][0]-out[1][0])/out[0][0],np.median((out[1][1]/out[0][1])[w1]),np.median((out[1][2]/out[0][2])[w1])))
