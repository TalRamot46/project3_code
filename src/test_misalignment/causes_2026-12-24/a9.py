from base import *
# Test 3: density, temperature, pressure of the early matter against the solution, 2 and 50 ns; share of mass
s=pv.Solution(3);P=s.P
def Tof(p,rho): return (p/s.r/rho/P['f']*rho**P['mu'])**(1/P['be'])
for t in(2.,50.):
    for ph in('2T','sn8'):
        q=Run(3,ph).at(t);m=q['mc'];ra,ua,pa=s.profile(m,q['t']);w=(m>1.5*s.mf(t))&(m<.95*s.ms(t))
        d=q['rho']/ra;T=Tof(q['p'],q['rho'])/Tof(pa,ra);pp=q['p']/pa;k=np.ones(15)/15;sm=lambda z:np.convolve(z,k,'same')
        d,T,pp=[sm(z)[w][10:-10] for z in(d,T,pp)];mm=m[w][10:-10];dm=q['dm'][w][10:-10];E=(q['p']*q['rho']**-1.25/(pa*ra**-1.25));E=sm(E)[w][10:-10]
        print(t,ph,'max rho %.3f at %.1f mg; min T %.3f; p range %.3f-%.3f; min Sigma %.3f; mass share with |drho|>5%%: %.2f'%(d.max(),mm[d.argmax()]*1e3,T.min(),np.quantile(pp,.02),np.quantile(pp,.98),E.min(),dm[abs(d-1)>.05].sum()/dm.sum()))
