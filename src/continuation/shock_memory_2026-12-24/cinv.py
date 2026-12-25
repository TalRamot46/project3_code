"""Exact nonlinear inversion: from the shock path m_s(t) (strong shock, ideal gas g on the shocked side, rho0=1) to the pressure at the surface m=0 (or m=mf(t)).
Characteristic net: node(i,j) = C- leaving shock point i, C+ arriving at shock point j."""
import numpy as np
def invert(t,ms,Dm,g,v0=1.,mf=None,tol=.03,noisy=False):
    """t: grid; ms, Dm=dm_s/dt on it. Returns (time, pressure) at the surface for t< z0 t_end"""
    p=2/(g+1)*Dm**2*v0; u=2/(g+1)*Dm*v0; v=np.full_like(p,(g-1)/(g+1)*v0); lS=np.log(p*v**g); lm=np.log(ms)
    mf=(lambda x:0*x) if mf is None else mf
    n0=max(3,t.size//10); s0=float(np.clip(np.polyfit(lm[:n0],lS[:n0],1)[0],-2,2))
    S=lambda m: np.exp(np.interp(np.log(np.maximum(m,1e-300)),lm,lS)+np.minimum(np.log(np.maximum(m,1e-300))-lm[0],0)*s0)   # entropy of each mass element (power law before the first point)
    Cf=lambda P,m: np.sqrt(g*P/(S(m)/P)**(1/g))
    T,M,P,U=t.copy(),ms.copy(),p.copy(),u.copy(); out=[]; J=np.arange(t.size)
    for k in range(1,t.size):
        # left parent A=(i,j-1): on C-_i ; right parent B=(i+1,j): on C+_j
        Ta,Ma,Pa,Ua=T[:-1],M[:-1],P[:-1],U[:-1]; Tb,Mb,Pb,Ub=T[1:],M[1:],P[1:],U[1:]; Ca=Cf(Pa,Ma); Cb=Cf(Pb,Mb); C1,C2=Ca,Cb
        for it in range(3):
            # m=Ma-C1(t-Ta) ; m=Mb-C2(Tb-t)
            tt=(Ma+C1*Ta-Mb+C2*Tb)/(C1+C2); mm=Ma-C1*(tt-Ta)
            # C-: P-Pa=C1(U-Ua) ; C+: P-Pb=-C2(U-Ub)
            uu=(Pb-Pa+C1*Ua+C2*Ub)/(C1+C2); pp=Pa+C1*(uu-Ua); mc=np.maximum(mm,ms[0]*1e-6); pp=np.maximum(pp,1e-30); Cn=Cf(pp,mc); C1=.5*(Ca+Cn); C2=.5*(Cb+Cn)
        if noisy:       # weak crossings of noisy data are averaged
            odd=(tt<Ta)|(tt>Tb)|~((pp>.3*np.minimum(Pa,Pb))&(pp<3*np.maximum(Pa,Pb))); uz=(Pb-Pa+Ca*Ua+Cb*Ub)/(Ca+Cb); pz=np.clip(Pa+Ca*(uz-Ua),.3*np.minimum(Pa,Pb),3*np.maximum(Pa,Pb)); th=.5*(Ta+Tb)
            uu=np.where(odd,uz,uu); pp=np.where(odd,pz,pp); mm=np.where(odd,.5*(Ma-Ca*(th-Ta)+Mb-Cb*(Tb-th)),mm); tt=np.where(odd,th,tt); bad=~(np.isfinite(tt)&np.isfinite(pp))
        else: bad=~(np.isfinite(tt)&np.isfinite(pp)&(tt>=Ta*(1-tol))&(tt<=Tb*(1+tol))&(pp>1e-29))      # characteristics cross: a second shock, stop there
        if bad.any(): n=np.argmax(bad); tt,mm,pp,uu,Ta,Ma,Tb,Mb,Pb=[z[:n] for z in(tt,mm,pp,uu,Ta,Ma,Tb,Mb,Pb)]
        if tt.size==0: break
        F=mm-mf(tt); Fb=Mb-mf(Tb); hit=(F<=0)&(Fb>0)
        for q in np.where(hit)[0]:
            w=Fb[q]/(Fb[q]-F[q]); out.append((Tb[q]+w*(tt[q]-Tb[q]),Pb[q]+w*(pp[q]-Pb[q])))
        ok=F>0
        if not ok.any(): break
        # keep contiguous part: nodes with m>0 ; the surface is reached first for small i
        i0=np.argmax(ok); T,M,P,U=tt[i0:],mm[i0:],pp[i0:],uu[i0:]
        if T.size<2: break
    o=np.array(sorted(out)); return o[:,0],o[:,1]
if __name__=='__main__':
    from eig2 import xi
    for g,c in((1.4,0.),(1.25,-.45),(1.4,-.4),(1.3,.4)):           # self-similar check: p0=1*t^c
        k=1/np.sqrt(xi(c,g)); d=1+c/2; t=np.geomspace(1e-3,1,1200); a,b=invert(t,k*t**d,k*d*t**(d-1),g); from deaf import z0
        print('g',g,'c',c,'n',a.size,'p/p0 err max %.2e'%np.max(np.abs(b/a**c-1)[a>3e-3]),' last time %.4f  z0 %.4f'%(a.max(),z0(c,g)[0]))
