import sys; from rth import *; from concurrent.futures import ProcessPoolExecutor
B={'Au':(.169653,.411458),'Cu':(.50678,.39303),'Al':(.56322,.42221)}; MS={'Au':(.012138,.77604),'Cu':(.012789,.78607),'Al':(.0074417,.7889)}
def job(a):
    mat,mod,bf,t1,dl=a; b,eta=B[mat]; ms=MS[mat][0]*t1**MS[mat][1]
    mode,chi={'1T':('marshak',1e4),'2T':('marshak',1.),'TR':('transport',1.)}[mod]
    tout=np.array([x for x in(.1,.2,.5,1,2,5,10,20,50) if x<=t1]); tt=np.unique(np.concatenate([tout*f for f in np.geomspace(.87,1.15,25)])); tt=tt[tt<=t1]
    d=run(MAT[mat],mode,Bb=b*bf,etab=-eta,chi=chi,t0=1e-5,t1=t1,mmin=1e-8,mmax=1.25*ms,dlm=dl,tout=tt,rt=1)
    o=d['o']; r=[]
    for x in tout:
        w=(tt>.865*x)&(tt<1.155*x); r.append(1-np.exp(np.mean(np.log(o[w,2]/(MS[mat][0]*tt[w]**MS[mat][1])))))
    np.savez_compressed('out/runs/transport_%s_%s_B%g.npz'%(mat,mod,bf),out=o,columns=np.array('t_ns m_heat m_shock p_front optical_depth T_m0 Er_surface F_surface E_matter E_absorbed p_peak Tm_over_Tr_mid'.split()),tout=tout,lag=np.array(r),config=json.dumps(dict(mat=mat,model=mod,bath_factor=bf,t_end=t1,dlm=dl,mode=mode,chi=chi,t0=1e-5,nang=16,rt=1)))
    return a,dict(zip(tout.tolist(),np.round(r,4).tolist())),d['st'],round(d['wall'],1)
if __name__=='__main__':
    J=[(m,k,b,20. if m=='Au' else 50.,float(sys.argv[1])) for m in('Au','Cu','Al') for k,b in(('1T',1.),('2T',1.),('TR',1.),('TR',1.0656))]
    with ProcessPoolExecutor(2) as ex:
        for x in ex.map(job,J): print(*x,flush=True)
