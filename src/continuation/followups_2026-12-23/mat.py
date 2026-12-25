from recalc import *
o={}
for n,t in(('Au','test1'),('Cu','test5'),('Al','test6')):
    h=M.load_test(t).h; o[n]=dict(alpha=float(h.alpha),beta=float(h.beta),lam=float(h.lambdap),mu=float(h.mu),r=float(h.r),tau=float(h.tau)); print('ok',n,o[n])
json.dump(o,open('mat.json','w'))
