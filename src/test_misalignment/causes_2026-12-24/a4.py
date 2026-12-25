from a3 import *
LS=ct.CDLL('./libhs.so');LS.hs.argtypes=[ct.c_int]+[A]*4+[D]*3+[ct.c_int,D,D,A,A,D,D,D]+[A]*3
def job4(a):
    i,ph,t0,T=a;s=pv.Solution(i);P=s.P;r=Run(i,ph);q=r.at(t0);t0=q['t']; pf=lambda t:s.psh*np.asarray(t)**s.ts
    t,m,p=hist(i,ph);hm,hp=I(t,m,s.mf),I(t,p,pf)
    M=np.r_[0,q['mr']];dx=q['dm']/q['rho'];N=len(dx)
    x=np.r_[0,np.cumsum(dx)]                     # nodes (relative)
    # velocity of the nodes from the stored one: check whether it belongs to left/right node or cell
    uc=q['u'];u=np.r_[uc[0],.5*(uc[1:]+uc[:-1]),0.]
    lt=np.linspace(np.log(t0),np.log(T),900);rho,pr,res=np.zeros(N),np.zeros(N),np.zeros(2)
    LS.hs(N,M,x,u,np.maximum(q['p'],1e-3),P['g'],t0*1e-9,T*1e-9,900,lt[0]+np.log(1e-9),lt[1]-lt[0],np.log(hm(np.exp(lt))),np.log(hp(np.exp(lt))),.3,1.,.1,rho,pr,res)
    ms=s.ms(T);mc=q['mc'];h=.5*np.median(pr[(mc>.6*ms)&(mc<.8*ms)]);j=np.where(pr>h)[0][-1];fr=np.interp(h,[pr[j+1],pr[j]],[mc[j+1],mc[j]])
    mf=s.mf(T);ra,ua,pa=s.profile(mc,T);w=(mc>1.5*mf)&(mc<.97*ms);g=P['g'];ent=1-np.median((pr*np.maximum(rho,1e-99)**-g/(pa*ra**-g))[w]);e=pv.errors(s,path(i,ph),T);l0=pv.errors(s,path(i,ph),t0)
    return 'Test %d %-8s from %.3g to %g ns: lag at start %.4f; end hydro %.4f run %.4f | entropy hydro %.4f run %.4f'%(i,ph,t0,T,l0[0],1-fr/ms,e[0],ent,e[1])
if __name__=='__main__':
    with ProcessPoolExecutor(2) as ex:
        for x in ex.map(job4,[(4,ph,t0,T) for T in(2.,50.) for t0 in(.5,1.) for ph in('chi1000','2T','sn8')]): print(x,flush=True)
