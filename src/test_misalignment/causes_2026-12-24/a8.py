from a4 import *
with ProcessPoolExecutor(2) as ex:
    for x in ex.map(job4,[(i,ph,t0,2.) for i,t0 in((6,.1),(6,.3),(5,.1),(1,.1),(2,.1)) for ph in('chi1000','2T','sn8')]): print(x,flush=True)
print('budget [points]: patching | non-eq. before t0 | after t0 | transport (S8 - diffusion) | total S8')
relay={(1,2):.0196,(1,20):.0120,(2,2):.0100,(2,20):.0060,(4,2):.123,(4,50):.049,(5,2):.016,(5,50):.014,(6,2):.029,(6,50):.025}
for i in range(1,7):
    s=pv.Solution(i)
    for t in((2,20) if i<3 else (2,50)):
        e={p:pv.errors(s,path(i,p),t) for p in('chi1000','2T','sn8','imc1')}
        g=lambda p,k:np.nan if e[p] is None else 100*e[p][k]
        print('T%d %2d ns | lag: 1T %.2f  2T-1T %.2f  S8-2T %.2f  tot %.2f (IMC %.2f) | relay-1T %.2f | entropy: 1T %.1f  2T-1T %.1f  S8-2T %.1f  tot %.1f'%(i,t,g('chi1000',0),g('2T',0)-g('chi1000',0),g('sn8',0)-g('2T',0),g('sn8',0),g('imc1',0),100*relay.get((i,t),np.nan)-g('chi1000',0),g('chi1000',1),g('2T',1)-g('chi1000',1),g('sn8',1)-g('2T',1),g('sn8',1)))
