import re; s=open('t5.py').read(); s=s.split("if __name__")[0]; exec(s)
def tsub(L,p,mf,rho0,r):
    t=np.geomspace(1e-9,1e-1,4000); a=L['cp']; ms=np.sqrt((2+r)*rho0*p(t)/((1+a)*(2+a)))*t; i=np.where(mf(t)>ms)[0]; return t[i[-1]] if i.size else 1e-8
if __name__=='__main__':
    for m,sx in(('Cu','cu'),('Al','al')):
        ts=np.array([.5,1,2,5,10,20]); k,PJ=KP[m]; r=MAT[m]['r']; sn=np.array([v[1] for v in S[sx+'_sn8']])[:6]; ch=np.array([v[1] for v in S[sx+'_chi1000']])[:6]
        for tr,ref in((False,ch),(True,sn)):
            L,p,mf=curves0(m,tr); t0=max(tsub(L,p,mf,MAT[m]['rho0'],r),1e-7); Q=[]
            for d in(.012,.006): Q.append(target(p,mf,MAT[m]['rho0'],0.,1+r,k,1-PJ,ts,t0=t0,msmax=1.3*ch[-1],dlm=d)[:,1])
            e=2*Q[1]-Q[0]; print(m,'TR' if tr else '1T','t0 %.3g'%t0,'extrapolated/ref',np.round(e/ref,4),'d=.006',np.round(Q[1]/ref,4),flush=True)
