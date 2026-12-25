"""linear response of the shock mass to a drive perturbation p = p0 t^a (1 + A t^-q): momentum estimate against the Lagrangian hydro"""
from tm import *
def kap(a,q): return (1+a)*(2+a)/((1+a-q)*(2+a-q))
DOM={0.0:2.0,-.5:.3}
def one(z):
    a,om,gam,q=z; T=1e-8; A=2e-4 if a>0 else 1e-3; ct.c_double.in_dll(L,'TS').value=1e-4 if a>0 else 1e-6; rho0=10.0; P0=1e14; r=[]
    # piston at m = 0 (Mf tiny), strong-shock estimate of the domain
    ms=target(1500,rho0,om,gam,DOM[om],T,1e-12,1.0,P0,a)['ms2']; f=lambda s:target(6000 if a>0 else 3000,rho0,om,gam,1.3*ms,T,1e-12,1.0,P0,a,s*A,-q,0.0)['ms2']; return (z,(np.log(f(1))-np.log(f(-1)))/(2*A),(1-om)/(2-om)*kap(a,q))
if __name__=='__main__':
    J=[(a,om,1.25,q) for a,om in((16/23,0.0),(-43/96,0.0),(-43/96,-.5)) for q in((0,.1,.2,.3,.4,.45,.5) if a<0 else (0,.4,.8,1.2,1.39,1.5))]+[(-43/96,0.0,3.1,q) for q in(0,.2,.4)]; O=json.load(open('kappa.json')) if __import__('os').path.exists('kappa.json') else []; dn={tuple(o[0]) for o in O}; J=[j for j in J if j not in dn]
    with Pool(2) as p:
        for z,n,t in p.imap(one,J): O.append((z,n,t)); json.dump(O,open('kappa.json','w')); print('ok a %.3f om %.1f gam %.2f q %.2f  hydro %.4f  law %.4f  ratio %.3f'%(*z,n,t,n/t),flush=True)
    json.dump(O,open('kappa.json','w'))
