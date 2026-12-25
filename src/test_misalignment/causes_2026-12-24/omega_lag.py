from mom import *
# pressure 15% low before t1 = 0.1 ns, piston at m = 0; lag against the same run without the hole
def one(a):
    i,T=a;s=pv.Solution(i);om=s.P['om'];pf=lambda t:s.psh*np.asarray(t)**s.ts;z=lambda t:0*t
    lo=lambda t:pf(t)*np.where(np.asarray(t)<.1,.85,1.)
    r=run(i,T,z,pf)[0];q=run(i,T,z,lo)[0]
    e=(1-om)/(2-om);ts=s.ts;hole=.15*(.1/T)**(1+ts)      # Delta I / I(T)
    full=1-(dbl(lo,T,1e-9)[0]/dbl(pf,T,1e-9)[0])**e
    return i,T,100*(q-r)/(1-r),100*hole,100*e*(2+ts)*hole,100*full
if __name__=='__main__':
    with ProcessPoolExecutor(2) as ex: R=list(ex.map(one,[(i,T) for i in(3,1,4) for T in(.5,2.,10.,50.)]))
    for i in(3,1,4):
        q=[r for r in R if r[0]==i];s=pv.Solution(i);print('omega %+.1f'%s.P['om'],'exponent of m_s: (2+tau_s)(1-om)/(2-om) = %.4f, solution %.4f'%((2+s.ts)*(1-s.P['om'])/(2-s.P['om']),s.a))
        for r in q: print('   t %4g ns: hole/impulse %.2f%% | lag hydro %.2f, simple formula %.2f, full double integral %.2f'%(r[1],r[3],r[2],r[4],r[5]))
        print('   measured slope 2-50 ns: %.3f; -(1+tau_s) = %.3f'%(np.log(q[3][2]/q[1][2])/np.log(25),-(1+s.ts)))
    print('delay equivalent, Test 1 at 2, 50 ns [ps]:',[1e3*.15*(.1/T)**(1-.4479)*T/(1-.4479) for T in(2.,50.)])
