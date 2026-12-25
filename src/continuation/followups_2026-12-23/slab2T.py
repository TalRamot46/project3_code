from exact2T import *
D=json.load(open('exact2T.json')); o={}
for L in(1e2,1e3,1e4):
    d=D['%g'%L]; e=Exact2T(L,.053924); ms,mf=np.exp(d['lms']),d['xif']*e.ms; r=e.sh.integrate(ms,mf,1e-9,dense=True); m=np.linspace(mf,ms,200); o['%g'%L]=dict(m=m.tolist(),p=r['sol'].sol(m)[1].tolist())
json.dump(o,open('slab2T.json','w')); print('ok')
