from exact import *; from piston_shock import PistonShock
D=json.load(open('line15.json')); H={}
for r in D:
    if r['ep'] not in('0.1','0.25','0.35'): continue
    t=float(Fr(r['tau'])); h=H.setdefault(t,heat_solve(au_heat_kwargs(tau=t),0.0)); ps=PistonShock(rho0=r['rho0'],omega=r['om'],p0=h.Pf*h.A**h.a3*h.B**h.b3,tau=h.c3,gamma=1.25); ps.find_xsi_s_bisect(); ms=float(np.ravel(ps.shocked_mass(time=1e-9))[0]); mf=h.ablated_mass(time=1e-9); q=ps.solve(mass=np.array([mf,.5*(mf+ms)]),time=1e-9); Pi=float(q['pressure'][0])/(h.Pf*h.p_scale(1e-9)); x=r['ex']; e0=mf/ms; est=-r['a_up']*e0/(1+r['a_p']); w=r['om']; dp=x['Pp']/x['Pf0']-1
    print('ok %s %s rho0 %.4g a_up %.4f eps0 %.4f eps %.4f | ms/pat %.4f mf/mf0 %.4f p-/pf %.4f J %.4f | Pi-1 %.4f est %.4f | dms law %.4f exact %.4f | sim ms %.4f heat %.4f'%(r['pt'],r['ep'],r['rho0'],r['a_up'],e0,x['eps'],x['ms']/ms,x['mf']/mf,x['Pm']/x['Pf0'],x['J'],Pi-1,est,(1-w)/(2-w)*(-est+dp),x['ms']/ms-1,r['ms_sim']/x['ms'],r['mh_sim']/(x['mf']*x['y3'])))
