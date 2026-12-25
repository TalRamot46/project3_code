import sys; sys.argv=['x','Huo']
src=open('sens.py').read(); i=src.index("e=np.r_[0,.1"); exec(src[:i])
w=lambda x:.5*(1+np.tanh(x/.008))
def s(T,a): D,t,_=go(T); return np.log(D/D0)/np.log(1+a)
for a in(-.03,.03,.08): print('global %+.2f: %.3f'%(a,s(Tq*(1+a),a)),flush=True)
for a in(.03,.08,-.05):
    print('bin .6-.7 a %+.2f: %.3f | t<0.5: %.3f | 0.5-0.9: %.3f | t>0.9: %.3f'%(a,s(Tq*(1+a*w(tq-.6)*(1-w(tq-.7))),a),s(Tq*(1+a*(1-w(tq-.5))),a),s(Tq*(1+a*w(tq-.5)*(1-w(tq-.9))),a),s(Tq*(1+a*w(tq-.9)),a)),flush=True)
