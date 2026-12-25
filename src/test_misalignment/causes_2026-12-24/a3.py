from base import *
import ctypes as ct, json
from concurrent.futures import ProcessPoolExecutor
L=ct.CDLL('./libhy.so');A=np.ctypeslib.ndpointer(float);D=ct.c_double
L.hy.argtypes=[ct.c_int,A]+[D]*5+[ct.c_int,D,D,A,A,D,D,D]+[A]*4
FAC=1.10
N0=int(os.environ.get('N0','2000'))
def frames(i,ph):
    """(t, m, p, T, rho) of all stored frames"""
    if i==3 and ph in('chi1000','2T'):
        d=np.load(R+"misalignment/test3_on_the_solver/runs/cold_2T_30K%s.npz"%('_chi1000' if ph=='chi1000' else '')); m=d['m'][0].astype(float); mc=m-np.diff(m,prepend=0)/2
        for k in range(len(d['frames_t'])): yield d['frames_t'][k]*1e9,mc,d['frames_p'][k].astype(float),d['frames_rho'][k].astype(float)
    else:
        r=Run(i,ph)
        for k in range(len(r.t)): q=r.f(k); yield q['t'],q['mc'],q['p'],q['rho']
def front(P,mc,pp,rh):
    """heat front = steepest drop of ln(p rho^-gamma) behind the shock; shock = outermost cell compressed by 1.5"""
    r0=P['rho0']*((1-P['om'])*mc/P['rho0'])**(-P['om']/(1-P['om'])); k=np.where(rh>1.5*r0)[0]
    if not len(k): return 0,0
    msh=mc[k[-1]]; S=np.log(np.maximum(pp,1e-300))-P['g']*np.log(rh); n=np.searchsorted(mc,.88*msh)
    if n<8: return 0,msh
    d=-(S[2:n]-S[:n-2])/np.log(mc[2:n]/mc[:n-2]); d[mc[1:n-1]<.02*msh*(0 if P['om']>0 else 1)]=0; d[mc[1:n-1]<3e-6]=0
    j=int(np.argmax(d)); 
    return (mc[j+1],msh) if d[j]>2.5 else (0,msh)
def hist(i,ph):
    """mass and pressure at FAC times the heat front of the run: profiles, and before them the stored time series"""
    s=pv.Solution(i);P=s.P;t,m,p=[],[],[]
    for tt,mc,pp,rh in frames(i,ph):
        if tt<1e-4: continue
        mh,msh=front(P,mc,pp,rh)
        if not mh or msh<1.6*mh: continue
        pb=np.interp(FAC*mh,mc,pp)
        w=(mc>(FAC-.06)*mh)&(mc<(FAC+.06)*mh)
        if w.sum()>=3: pb=np.polyval(np.polyfit(mc[w]/mh-FAC,pp[w],1),0)
        t.append(tt);m.append(FAC*mh);p.append(pb)
    t,m,p=map(np.array,(t,m,p))
    f=path(i,ph) if i!=3 else R+"misalignment/test3_on_the_solver/runs/cold_2T_30K%s.npz"%('_chi1000' if ph=='chi1000' else '')
    d=np.load(f)
    if 'p_dense' in d.files and len(t) and (i!=3 or ph!='sn8'):
        st=d['series_t']*1e9;sm=FAC*d['m_heat'];sp=d['p_dense'].astype(float); pf=lambda x:s.psh*x**s.ts
        ok=np.isfinite(sm)&np.isfinite(sp)&(sp>0)&(sm>0)&(st>0)&(d['m_shock']>1.6*d['m_heat']); 
        g=lambda x,y,z:np.exp(np.interp(np.log(z),np.log(x),np.log(y)))
        t0=t[0]; o=ok&(st>t0)&(st<t0*2.5)
        if o.sum()>2:
            cp=np.median((sp/pf(st))[o]/(g(t,p/pf(t),st[o]))); cm=np.median(sm[o]/g(t,m,st[o])); e=ok&(st<t0)
            t,m,p=np.r_[st[e],t],np.r_[sm[e]/cm,m],np.r_[sp[e]/cp,p]
    return t,m,p
def run(i,T,hm,hp,N=2600):
    s=pv.Solution(i);P=s.P;ms=s.ms(T); lt=np.linspace(np.log(1e-6*T),np.log(T),900);t=np.exp(lt)
    m=np.maximum(hm(t),1e-12);p=hp(t)
    M=np.arange(0,1.12*ms,ms/N0);n=len(M)-1
    rho,pr,u=(np.zeros(n) for _ in range(3));res=np.zeros(2)
    L.hy(n,M,P['rho0'],P['om'],P['g'],1e-6*T*1e-9,T*1e-9,900,lt[0]+np.log(1e-9),lt[1]-lt[0],np.log(m),np.log(p),.3,1.0,.1,rho,pr,u,res)
    mc=.5*(M[1:]+M[:-1]);h=.5*np.median(pr[(mc>.6*ms)&(mc<.8*ms)]);j=np.where(pr>h)[0][-1];j=min(j,n-2);fr=np.interp(h,[pr[j+1],pr[j]],[mc[j+1],mc[j]])
    return 1-fr/ms,mc,rho,pr,u,res
def I(t,y,sc):
    r=np.log(y/sc(t)); return lambda x:sc(x)*np.exp(np.interp(np.log(x),np.log(t),r))
def job(a):
    i,T=a;s=pv.Solution(i);P=s.P;pf=lambda t:s.psh*np.asarray(t)**s.ts
    out={'T':T,'i':i}; H={}
    out['sol p_f at m=0']=run(i,T,lambda t:0*t,pf)[0]
    out['sol p_f at m_f sol']=run(i,T,lambda t:s.mf(t),pf)[0]
    for ph in('chi1000','2T','sn8'):
        try:t,m,p=hist(i,ph)
        except Exception as e: continue
        if t[-1]<T*.97: continue
        H[ph]=(I(t,m,s.mf),I(t,p,pf)); lag,mc,rho,pr,u,res=run(i,T,*H[ph]); 
        e=pv.errors(s,path(i,ph),T); mf,ms=s.mf(T),s.ms(T);ra,ua,pa=s.profile(mc,T);w=(mc>1.5*mf)&(mc<.97*ms); g=P['g']
        ent=1-np.median((pr*np.maximum(rho,1e-99)**-g/(pa*ra**-g))[w]); out['run '+ph]=(lag,e[0],ent,e[1])
    if 'chi1000' in H and '2T' in H:
        out['m 1T, p 2T']=run(i,T,H['chi1000'][0],H['2T'][1])[0]; out['m 2T, p 1T']=run(i,T,H['2T'][0],H['chi1000'][1])[0]
        t=np.array([.003,.01,.03,.1,.3,1,2,5,10,20,50]);t=t[t<=T]; out['p2T/p1T']=dict(zip(t.tolist(),np.round(H['2T'][1](t)/H['chi1000'][1](t),3).tolist())); out['p1T/pf']=dict(zip(t.tolist(),np.round(H['chi1000'][1](t)/pf(t),3).tolist())); out['m2T/m1T']=dict(zip(t.tolist(),np.round(H['2T'][0](t)/H['chi1000'][0](t),3).tolist()))
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(2) as ex:
        R=list(ex.map(job,[(i,2.) for i in range(1,7)]+[(4,50.),(5,50.),(6,50.),(1,20.)]))
    for o in R:
        print('--- Test %d, %g ns'%(o['i'],o['T']))
        for k,v in o.items():
            if k not in('i','T'): print('   %-20s'%k, ('hydro %.4f run %.4f | entropy deficit hydro %.4f run %.4f'%v if isinstance(v,tuple) else '%.4f'%v if isinstance(v,float) else v))
