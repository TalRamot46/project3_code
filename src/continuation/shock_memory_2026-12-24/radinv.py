"""Shock path (transport simulation, aluminum) -> ablation pressure by exact characteristics -> hohlraum temperature.  Nothing fitted to the runs."""
import sys; sys.path[:0]=['/home/claude/w/port','/home/claude/w/mem']
import os; os.chdir('/home/claude/w/port'); from pulses import P as PULSE; from chain import Chain; import pickle, numpy as np
from scipy.interpolate import UnivariateSpline
from cinv import invert
def p2T(ch,t,p):
    """ablation pressure history -> bath temperature (sequential, same relations as Chain.invert)"""
    c,e=ch.c,ch.e; n=t.size; Y=0.; k=1/e['cm']; dt=np.diff(t,prepend=0); Tb=np.zeros(n); mf=np.zeros(n); T=1.
    for i in range(n):
        for _ in range(80):
            Yn=Y+dt[i]*(c['m1']*T**e['mT'])**k; te=Yn/(c['m1']*T**e['mT'])**k; f=1.;h=1.
            if ch.tr: t1=(c['L1']*T**e['LT'])**(-1/e['eL']); x=np.log(te/t1); f=np.exp(np.interp(x,ch.U[0],ch.U[1])); h=np.exp(np.interp(x,ch.U[0],ch.U[2]))
            pn=c['p1']*T**e['pT']*te**e['cp']*f; Tn=T*(p[i]/pn)**(.5/e['pT'])
            if abs(Tn/T-1)<1e-9: break
            T=Tn
        Y=Yn; mf[i]=Y**e['cm']*h; Tb[i]=T*(1+c['B1']*T**(-e['LT'])*te**(-e['eL']))**.25
    return Tb,mf
def chainT(t,ms,ch,smooth=.0012,nit=3,n=700):
    g=1+ch.M['r']; v0=1/ch.M['rho0']; q=(t>.015)&np.isfinite(ms); x=np.log(t[q]); sp=UnivariateSpline(x,np.log(ms[q]),k=5,s=q.sum()*smooth**2); tt=np.geomspace(t[q][0],t[q][-1],n); X=np.log(tt); m=np.exp(sp(X)); D=m*sp.derivative()(X)/tt
    mf=lambda s:0*s
    for it in range(nit):
        a,b=invert(tt,m,D,g,v0,mf); k=np.isfinite(b)&(b>0)&(a>0); a,b=a[k],b[k]; u=np.r_[np.linspace(a[0]*.02,a[0],20)[:-1],a]; pp=np.r_[np.full(19,b[0]),b]; T,M=p2T(ch,u,pp); lu,lM=np.log(u),np.log(M); mf=lambda s:np.exp(np.interp(np.log(np.maximum(s,1e-9)),lu,lM))
    return u[19:],T[19:],pp[19:],M[19:],2/(g+1)*D**2*v0,tt
if __name__=='__main__':
    for mat in('Al','Cu'):
        R=pickle.load(open(f'pulses_{mat}.pkl','rb')); ch=Chain(mat,True)
        for n in('constant','ramp','peak','foot_main'):
            to,o=R[mat,n]; a,T,p,mf,ps,tt=chainT(o[:,0],o[:,2],ch); Tt=PULSE[n](a); w=a>.3; e=T[w]/Tt[w]-1; old,_=ch.invert(np.r_[0,np.linspace(.03,4,800)],np.r_[0,np.exp(UnivariateSpline(np.log(o[o[:,0]>.02,0]),np.log(o[o[:,0]>.02,2]),k=5,s=(o[:,0]>.02).sum()*.0012**2)(np.log(np.linspace(.03,4,800))))]); to2=np.linspace(.03,4,800); ow=(to2>.3)&(to2<a.max()); eo=old[1:][ow]/PULSE[n](to2[ow])-1
            print('%s %-10s known up to t=%.2f of 4 ns | T error, exact inversion: rms %.1f%% max %.1f%% mean %+.1f%% | momentum law: rms %.1f%% max %.1f%%'%(mat,n,a.max(),100*np.sqrt(np.mean(e**2)),100*abs(e).max(),100*e.mean(),100*np.sqrt(np.mean(eo**2)),100*abs(eo).max()),flush=True)
