"""Universal curve from self-similar ODEs only: Picard iteration on local exponents, smooth (Chebyshev) derivative in ln That, thin-limit slopes at the left end."""
from loc import *; from two import lims; import time,sys,pickle
from numpy.polynomial import chebyshev as Ch
G=np.array([.12,.18,.27,.4,.58,.82,1.15,1.6,2.25,3.2,4.6,6.8,10.5,18.]); lT=np.log(G); X=2*(lT-lT[0])/(lT[-1]-lT[0])-1; DX=2/(lT[-1]-lT[0]); NP=7
def deriv(Y,s0):
    """fit degree NP to Y (13+ points), slope at the left end imposed; returns dY/dlnT and rms residual"""
    A=Ch.chebvander(X,NP); D=np.array([Ch.chebval(X,Ch.chebder(np.eye(NP+1)[j])) for j in range(NP+1)]).T*DX; w=3.; Y=np.atleast_2d(Y.T).T; rs=.55*(Y[-1:]-Y[-2:-1])/(lT[-1]-lT[-2]); AA=np.vstack([A,w*D[:1],w*D[-1:]]); BB=np.vstack([Y,w*np.atleast_2d(s0)*np.ones((1,Y.shape[1])),w*rs]); c=np.linalg.lstsq(AA,BB,rcond=None)[0]; return D@c,np.sqrt(np.mean((A@c-Y)**2))
def family(m,bath=1.,npic=4,M=None,L=None,tag='',mode='transport'):
    L=L or lims(m); M=L['M']; eta=L['eta']; a=1/(2*L['S0']); names=('cv','cu','cp'); thin=dict(cm=L['hcm'],cv=L['hcv'],cp=L['hcp'],cu=L['hcm']+L['hcv']-1); thick=dict(cm=L['cm'],cv=L['cv'],cp=L['cp'],cu=L['cm']+L['cv']-1); sk=dict(cm=L['sm'],cv=L['sv'],cp=L['sp'],cu=L['sm']+L['sv']); g0=a*G[0]/(bath+a*G[0]); s0={k:(thin[k]-thick[k])/eta+sk[k]*g0 for k in thin}
    w=1/(1+G**1.5); cm=w*thin['cm']+(1-w)*thick['cm']; Ex=[np.outer(w*thin[k]+(1-w)*thick[k],np.ones(LQ.size)) for k in names]; S=[None]*G.size; H=[]
    for ip in range(npic):
        t0=time.time(); g=None; R=[]
        for j in range(G.size-1,-1,-1):
            q=Loc(M,G[j],cm[j],Ex[0][j].mean(),L['S0'],bath=bath,guess=S[j] or g,exps=[E[j] for E in Ex],mode=mode); S[j]=q; g=q; R.append((G[j],G[j]*L['depth'],q.xf/L['xf'],q.mf()/L['xf'],q.Pf/L['Pf'],q.S0/L['S0'],q.bs,q.f0,q.dep()*q.Th,Tf(M,*[f(q.at(.5,k)) for f,k in((float,4),(np.exp,2))]),q.W0,q.BB[0]))
        R=np.array(R)[::-1]; H.append(R); d,r=deriv(np.log([q.xf for q in S]),s0['cm']); rl=1. if ip<2 else .7; cm=rl*(thick['cm']+eta*d[:,0])+(1-rl)*cm; F=[q.onLQ() for q in S]; rr=[r]
        for k,nm in enumerate(names): d,r=deriv(np.array([f[k] for f in F]),s0[nm]); Ex[k]=rl*(thick[nm]+eta*d)+(1-rl)*Ex[k]; rr.append(r)
        print(m,'bath',bath,'pass',ip,'%.0fs'%(time.time()-t0),'fit residuals',np.round(rr,5)); print('  T    ',np.round(R[:,1],3)); print('  p/peq',np.round(R[:,4],4)); print('  mf/mf',np.round(R[:,3],4),flush=True)
        pickle.dump(dict(H=H,G=G,cm=cm,Ex=Ex,LQ=LQ,L=L,prof=[(q.o,q.xf,q.Pf,q.taus,q.F) for q in S]),open(f'fam2_{m}_{bath:g}{tag}.pkl','wb'))
    return H
if __name__=='__main__':
    tau=float(sys.argv[4]) if len(sys.argv)>4 else 0.; mode=sys.argv[5] if len(sys.argv)>5 else 'transport'; family(sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),L=lims(sys.argv[1],tau),tag=('' if tau==0 else f'_t{tau:g}')+('' if mode=='transport' else '_2T'),mode=mode)
