from ex import *; import pickle
d=pickle.load(open('line_Al_dn.pkl','rb'))[0.]
for t in(.01,.03):
    s=Ex(dict(MAT['Al']),t,4e-4,2.78,1.25); s.F,s.f0,s.bs=d['F'],d['f0'],d['bs']; L_.setf(s.F[0].size,s.F[0],s.F[1]); xf=1.328e-3; print(t,s.e)
    for xs in(4.0e-3,4.3e-3,4.6e-3,5e-3,5.5e-3,5.767e-3,6e-3,6.5e-3): st,o=s.shoot(xf,xs,True); print('  %.4g'%xs,st,None if o is None else 'x/xf %.4f z %.2f P %.3g'%(o[-1,1]/xf,o[-1,0],o[-1,4]),s.foot)
