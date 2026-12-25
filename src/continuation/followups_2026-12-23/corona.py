"""approach of the exact 2T family to the 1T limit: local exponents from successive differences, no 1T reference needed"""
from tt import *
def case(a):
    nm,tau,aP=a
    if nm=='Au': h=heat_solve(au_heat_kwargs(tau),0.0)
    else: h=M.load_test({'Cu':'test5','Al':'test6'}[nm]).h; tau=h.tau
    out=[]; x,P=h.xsi_f,h.Pf; lp=None; y=np.exp(np.linspace(np.log(2e-6),np.log(.9999),1500))
    for L in(3e5,1e5,3e4,1e4,3e3,1e3,3e2,1e2):
        w=Wave(h,L,alphaP=aP,rtol=1e-8).solve(x,P,tol=2e-8); x,P=w.x,w.Pf; Y=w.prof(y); T=w.theta(Y); Lam=4*h.r/h.beta*L*T**(4-w.aP)*Y[:,0]**-w.lamP/(Y[:,2]*Y[:,0]); lp=w.lamP; out.append((L,x,P,float(np.exp(np.interp(0,np.log(Lam),np.log(y)))),float(T.max()),float(np.interp(.5,y,Lam))))
    q=(h.k+h.lambdap)/(lp+h.mu); qy=h.k/(lp+h.mu); return dict(case=a,tau=tau,lamP=lp,pred=q,predy=qy,rows=out,xs=float(h.xsi_f),Ps=float(h.Pf),av=h.c1)
if __name__=='__main__':
    R=[]
    with Pool(2) as p:
        for r in p.imap(case,[('Au',0.0,1.5),('Au',.05,1.5),('Au',-.1,1.5),('Au',0.0,0.0),('Cu',0,None),('Al',0,None),('Au',.1,1.5),('Au',-.17,1.5)]):
            R.append(r); o=r['rows']; s=lambda i,j,k,c:np.log((o[k][c]-o[j][c])/(o[j][c]-o[i][c]))/np.log(o[j][0]/o[k][0]) if (o[k][c]-o[j][c])/(o[j][c]-o[i][c])>0 else np.nan
            print('ok',r['case'],'tau %.3f lamP %.4f pred exponent %.3f'%(r['tau'],r['lamP'],r['pred']),'xi slopes(1e3-1e5, 1e4... )',[round(float(s(i,i+2,i+4,1)),3) for i in range(0,4)],'P',[round(float(s(i,i+2,i+4,2)),3) for i in range(0,4)],'y_c slope %.3f (%.3f)'%(np.log(o[1][3]/o[3][3])/np.log(.1),r['predy']),flush=True)
            json.dump(R,open('corona.json','w'))
