from two import *; from rth import run
m=sys.argv[1]; Tmax=float(sys.argv[2]); dl=float(sys.argv[3]); L=lims(m); M=dict(L['M']); u=natural(M); eta=L['eta']; M['rho0']*=100
x=.5/(1+M['al']/M['b']*(1-1.5*M['mu'])+1.5*M['lam']); s=1-x*(1+M['lam']-M['al']*M['mu']/M['b']); a=1/(2*L['S0']); C=L['hPf']*L['hs'][2]/L['Pf']; tm=x/(s-x)/a
print(m,'eta %.4f cp %.4f t* %.4g ns t1 %.4g ns depth %.4f S0 %.4f | x %.4f (%.4f) s %.4f (%.4f) C %.4f | predicted max deficit %.4f at depth %.3f'%(eta,L['cp'],u['t'],u['t']*L['depth']**(-1/eta),L['depth'],L['S0'],x,(L['cp']-L['hcp'])/eta,s,L['sp'],C,1-C*tm**-x*(1+a*tm)**s,tm*L['depth']),flush=True)
t1=u['t']*(Tmax/L['depth'])**(1/eta); t0=1e-6*t1; mm=L['xf']*u['m']*(t1/u['t'])**L['cm']; rho=M['rho0']; ps=L['Pf']*u['p']*(t1/u['t'])**L['cp']; ms=np.sqrt((2+M['r'])*rho*ps*t1**2/((1+L['cp'])*(2+L['cp']))); print('mf %.3g ms %.3g'%(mm,ms))
kw=dict(t0=t0,t1=t1,mmin=1e-6*mm,mmax=1.35*ms,dlm=dl,tout=np.geomspace(1e-4*t1,t1,100))
r=run(M,'dirichlet',chi=1e4,**kw); print('1T',r['st'],'%.0fs'%r['wall'],flush=True); q=run(M,'transport',Bb=2*L['S0']*u['t']**eta,etab=-eta,**kw); print('TR',q['st'],'%.0fs'%q['wall'],flush=True); np.savez(f'blind_{m}_early.npz',one=r['o'],tr=q['o'],T=(r['o'][:,0]/u['t'])**eta*L['depth'])
o=r['o'][60]; print('check 1T sim/ODE: p %.4f mf %.4f F %.4f'%(o[3]/(L['Pf']*u['p']*(o[0]/u['t'])**L['cp']),o[1]/(L['xf']*u['m']*(o[0]/u['t'])**L['cm']),o[7]/u['ac']/(L['S0']*(o[0]/u['t'])**-eta)))
