import sys; from rth import *; from concurrent.futures import ProcessPoolExecutor
eta=(3*.0701-2)/(4+2*.6726-4*.0701)
T1=1000.;tout=np.array([1,2,5,10,20,50,100,200,500,1000.]);tt=np.unique(np.concatenate([tout*f for f in np.geomspace(.87,1.15,25)]));tt=tt[tt<=T1]
def go(mode,chi,Bb,rt,dl=.01,t1=T1):
    return run(MAT['Be'],mode,Bb=Bb,etab=eta,chi=chi,t0=1e-4,t1=t1,mmin=1e-7,mmax=3.6,dlm=dl,tout=tt,rt=rt)
def av(o,c): return np.array([np.exp(np.mean(np.log(o[(tt>.865*x)&(tt<1.155*x),c]))) for x in tout])
def job(a):
    n,mode,chi,B,rt=a;d=go(mode,chi,B,rt);return n,av(d['o'],1),av(d['o'],2),av(d['o'],4),av(d['o'],7),d['st'],d['wall']
if __name__=='__main__':
    with ProcessPoolExecutor(2) as ex:
        n,mh,ms,L,F,st,w=ex.submit(job,('D','dirichlet',1e4,0.,0)).result()
        acT4=4*pv_sig if False else 29.9792458*1.3718e10*1e-18; B=2*F/acT4*tout**-eta; print('B_bath from the flux:',np.round(B,3),'eta %.4f'%eta,'wall %.0f'%w,flush=True); B0=float(np.median(B[3:]))
        J=[('1T rt0','marshak',1e4,B0,0),('1T','marshak',1e4,B0,1),('2T','marshak',1.,B0,1),('TR','transport',1.,B0,1),('TR milne','transport',1.,B0*1.0656,1)]
        res={'D':(mh,ms,L)}
        for n,a,b,c,f,st,w in ex.map(job,J): res[n]=(a,b,c); print(n,st,'%.0fs'%w,flush=True)
    print('t',tout)
    g=lambda x,y,k:np.round(100*(1-res[x][k]/res[y][k]),2)
    print('shock: rad. energy (1T rt1 vs rt0)',g('1T','1T rt0',1));print('heat front, same             ',g('1T','1T rt0',0))
    print('shock: equilibration 2T vs 1T',g('2T','1T',1));print('shock: transport TR vs 2T    ',g('TR','2T',1));print('shock: TR milne vs 2T        ',g('TR milne','2T',1))
    print('heat front: 2T vs 1T',g('2T','1T',0),'TR vs 2T',g('TR','2T',0))
    print('heat front 1T rt0 / t^cm rel. to last',np.round(res['1T rt0'][0]/tout**(-(3*.0701-2*.6726-2)/(4+2*.6726-4*.0701))*1e3,3)); np.savez('out/runs/be_transport.npz',t=tout,**{k.replace(' ','_'):np.array(v) for k,v in res.items()})
