from cmp2T import *
D=json.load(open('exact2T.json')); sys.path.insert(0,str(P3/'src/continuation')); from twoT_sim import gP_of_L
h=heat_solve(au_heat_kwargs(0.0),0.0)
for L in(1e2,1e3,1e4):
    d=D['%g'%L]; gp=gP_of_L(h,L,1.78); print('ok L %g kP0 %.4g gP %.3e'%(L,1/(gp*(1.160451812e6)**1.5),gp),'mf %.5g ms %.5g'%(d['mf']*1e3,d['ms']*1e3),'coupled/unc x %.4f'%(d['xif']/d['unc_x']))
    e=Exact2T(L,.053924); r=e.sh.integrate(np.exp(d['lms']),d['xif']*e.ms,1e-9); mdf=.515625*d['mf']/1e-9; print('ok   p+ %.4g Mbar p- %.4g unc %.4g V+ %.4g u+ %.4g km/s'%(r['p']/1e12,(r['p']+mdf**2*r['V'])/1e12,d['unc_P']*e.ps/1e12,r['V'],r['u']/1e5))
    for fn in sorted(glob.glob('runs2T/PL1e%d_line_G5*'%round(np.log10(L)))):
        q,mc,mh,_=sim(fn); a=.25**.515625; ex=q['rho']/q['ri']-1; k=np.where(ex>3)[0][-1]; hv=.5*np.max(ex[k-3:k+1]) if False else 4.0*1.0625; j=np.where(ex>hv)[0][-1]; ms=float(np.interp(-hv,-ex[j:j+2],mc[j:j+2])); y=np.array(d['y']); g=(y>1e-3)&(y<.97); mm=y[g]*d['mf']*a; s=lambda f,z:np.interp(mm,mc,f)/z-1; Ts=1.160451812e6; ps=d['ps']*.25**(-43/96)
        # mass-weighted-free: uniform in ln y below 0.1, uniform in y above
        for nm,z in(('Tm',s(q['T'],np.array(d['T'])[g]*Ts)),('Tr',s(q['Tr'],np.array(d['W'])[g]**.25*Ts)),('p',s(q['p'],np.array(d['P'])[g]*ps))): print('ok   ',fn.split('_')[-2],nm,'max|dev| y>1e-3 %.4f  y>1e-2 %.4f rms(y>1e-2) %.5f'%(abs(z).max(),abs(z[y[g]>1e-2]).max(),np.sqrt(np.mean(z[y[g]>1e-2]**2))),end=' ')
        print('ms sim/ex %.4f mh %.4f'%(ms/(d['ms']*a),mh/(d['mf']*a*d['y3'])),flush=True)
