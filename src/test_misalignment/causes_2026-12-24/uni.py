from mom import *
def psol(s,mb):
    """pressure of the patched solution at the mass mb(t)"""
    return lambda t:np.array([s.psh*x**s.ts*s.sh(max(min(mb(x)/s.ms(x),.98),1e-7)*s.xs)[2] for x in np.atleast_1d(t)])
def J(p,T,t0): return dbl(p,T,t0,2500)[0]
def job(a):
    i,T=a;s=pv.Solution(i);P=s.P;e=(1-P['om'])/(2-P['om']);pf=lambda t:s.psh*np.asarray(t)**s.ts;H={}
    for ph in('chi1000','2T','sn8'):
        try:
            t,m,p=hist(i,ph)
            if t[-1]>.97*T: H[ph]=(I(t,m,s.mf),I(t,p,pf),t[0])
        except Exception as x: pass
    if i==4: t0=.3
    else: t0=1e-6*T
    out=[i,T]; E={ph:pv.errors(s,path(i,ph),T) for ph in('chi1000','2T','sn8')}
    if 'chi1000' in H:
        m,p,_=H['chi1000'];a=J(psol(s,m),T,t0);b=J(p,T,t0);out+=[('patching',100*(1-(b/a)**e),100*E['chi1000'][0])]
        q=s.a-(-s.cm)            # y^ ~ t^-q
        d=np.log((s.Pi(T)-1)/(s.Pi(T*1.05)-1))/np.log(1.05); K=(1+s.ts)*(2+s.ts)/((1+s.ts-d)*(2+s.ts-d)); 
        eps=(psol(s,m)(T)[0]-p(T))/pf(T); out+=[('closed form e K eps, q=%.3f K=%.2f eps=%.4f'%(d,K,eps),100*e*K*eps,100*E['chi1000'][0])]
    if 'chi1000' in H and '2T' in H: out+=[('equilibration',100*(1-(J(H['2T'][1],T,t0)/J(H['chi1000'][1],T,t0))**e),100*(E['2T'][0]-E['chi1000'][0]))]
    if 'sn8' in H and '2T' in H: out+=[('transport',100*(1-(J(H['sn8'][1],T,t0)/J(H['2T'][1],T,t0))**e),100*(E['sn8'][0]-E['2T'][0]))]
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(2) as ex:
        for o in ex.map(job,[(1,2.),(2,2.),(3,2.),(4,2.),(5,2.),(6,2.),(1,20.),(2,20.),(3,50.),(4,50.),(5,50.),(6,50.)]):
            print('T%d %g ns'%(o[0],o[1]))
            for n,a,b in o[2:]: print('    %-60s impulse %.2f | run %.2f'%(n,a,b))
