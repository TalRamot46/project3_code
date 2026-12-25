import re; s=open('t5.py').read(); s=s.split("if __name__")[0]; exec(s)
for t0,N,pw in((1e-5,1,.012),(1e-7,1,.012),(1e-7,1,.006)):
    for m,sx in(('Cu','cu'),('Al','al')):
        ts=np.array([.5,1,2,5,10,20]); k,PJ=KP[m]; r=MAT[m]['r']; sn=np.array([v[1] for v in S[sx+'_sn8']])[:6]; ch=np.array([v[1] for v in S[sx+'_chi1000']])[:6]; R=[]
        w=time.time()
        for tr,ref in((False,ch),(True,sn)): L,p,mf=curves0(m,tr); o=target(p,mf,MAT[m]['rho0'],0.,1+r,k,1-PJ,ts,t0=t0,msmax=1.3*ch[-1],dlm=pw); R.append(np.round(o[:,1]/ref,4))
        L,p,mf=curves0(m,False); o=target(p,lambda t:1e-2*mf(t),MAT[m]['rho0'],0.,1+r,0.,0.,ts,t0=t0,msmax=1.3*ch[-1],dlm=pw); print(t0,N,m,'diff/1T',R[0],'TR/S8',R[1],'patched/1T',np.round(o[:,1]/ch,4),'%.0fs'%(time.time()-w),flush=True)
