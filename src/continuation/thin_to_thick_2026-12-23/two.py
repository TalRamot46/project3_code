from ss import *
from p2lib import load,C as CC
import pickle,os,sys
def lims(m,tau=0.):
    fn=f'lim_{m}.pkl' if tau==0 else f'lim_{m}_{tau:g}.pkl'
    if os.path.exists(fn): return pickle.load(open(fn,'rb'))
    M=MAT[m]; e=Thick(M,tau); h=Thin(M,tau=tau); r=dict(M=M,cm=e.cm,cv=e.cv,cp=e.cp,eta=e.eta,xf=e.xf,Pf=e.Pf,S0=e.Z0,depth=e.depth,hcm=h.cm,hcv=h.cv,hcp=h.cp,hcT=h.cT,hf0=h.f0,hPf=h.Pf,hs=h.scale(e.Z0/2),ho=h.o,eo=e.o); 
    A=np.array([[1,-M['lam'],-M['al']],[1,M['mu'],M['b']],[2,2-M['mu'],-M['b']]]); d=np.linalg.solve(A,[0,1,0]); r['sm'],r['sv'],r['sT']=d; r['sp']=2*d[0]+d[1]; pickle.dump(r,open(fn,'wb')); return r
if __name__=='__main__':
    for m in('Au','Cu','Al'):
        L=lims(m); u=natural(L['M']); A=load(f'{m}_r100_TR_d0.01_T1_k1.npz'); T=A[:,0]/u['t']; Th=T**L['eta']; x=(L['cp']-L['hcp'])/L['eta']; a=1/(2*L['S0']); s=L['sp']; C=L['hPf']*L['hs'][2]/L['Pf']; sim=A[:,3]/(L['Pf']*u['p']*T**L['cp'])
        thm=x/(s-x)/a; pm=C*thm**-x*(1+a*thm)**s; j=np.argmin(np.where(Th<2,sim,9)); 
        print(m,'x %.4f s_p %.4f a %.4f C %.4f'%(x,s,a,C),'| minimum: theory That %.3f (T %.3f) p/peq %.4f ; sim T %.3f p/peq %.4f'%(thm,thm*L['depth'],pm,Th[j]*L['depth'],sim[j]))
        thx=np.geomspace(thm,50,4000); q=C*thx**-x*(1+a*thx)**s; X=thx[np.argmin(abs(q-1))]; print('   crossing p=p_eq at That %.3f T %.3f'%(X,X*L['depth']))
        for v in(.3,.5,.7,1,1.5,2,3):
            if v/L['depth']>Th[0]: print('   T %.2f sim %.4f thin+bath %.4f'%(v,np.interp(v,Th*L['depth'],sim),C*(v/L['depth'])**-x*(1+a*v/L['depth'])**s),end='')
        print()
