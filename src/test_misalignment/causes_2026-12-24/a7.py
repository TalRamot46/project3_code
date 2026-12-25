from a3 import *
SIG=pv.SIG
def rf(i,ph):
    if i==3 and ph=='chi1000': return None
    r=Run(i,ph); return r
def job7(a):
    i,ph=a;s=pv.Solution(i);P=s.P;g=P['g'];r=rf(i,ph)
    if r is None: return ''
    rows=[];fr=[]
    for k in range(len(r.t)):
        if r.t[k]<1e-3: continue
        q=r.f(k);mh,msh=front(P,q['mc'],q['p'],q['rho'])
        if not mh or msh<1.4*mh: continue
        q['mh'],q['msh']=mh,msh;fr.append(q)
        w=(q['mc']>1.15*mh)&(q['mc']<.93*msh)
        if w.sum()<6: continue
        Tm,Tr=q['T_material']/HEV,q['T_rad']/HEV;kap=P['k0']*Tm**-P['al']*q['rho']**P['la'];od=np.sum((kap*q['dm'])[w]);m=q['mc']
        F=-(4*SIG/3)/(.5*(kap[1:]+kap[:-1]))*np.diff(Tr**4)/np.diff(m);e=q['p']/s.r/q['rho'];H=-q['t']*1e-9*np.diff(F)/q['dm'][1:-1]/e[1:-1]
        Fs=s.E1*(-2*s.cu-s.cm)/1e-9*q['t']**(-2*s.cu-s.cm-1)
        # net radiative energy entering the shocked matter from the front side over the age, relative to its internal energy
        j=np.argmin(abs(m-1.15*mh)); net=F[j]*q['t']*1e-9/np.sum((e*q['dm'])[w])
        rows.append((q['t'],od,np.max(abs(H[w[1:-1]])),abs(F[j])/Fs,net,Tm[w].max()*100,np.max(abs(Tr/Tm-1)[w])))
    rows=np.array(rows);S=lambda z,m:np.interp(np.log(m),np.log(z['mc']),np.log(z['p'])-g*np.log(z['rho']))
    out='T%d %s'%(i,ph)
    for x in(.003,.01,.03,.1,.3,.5,1,2,5,20,50):
        k=np.argmin(abs(np.log(rows[:,0]/x)))
        if abs(np.log(rows[k,0]/x))<.25: out+='\n    t %.3g: OD shocked %.3g | max|H| %.1e | F(1.15mh)/Fs %.1e | net/E %.1e | Tmax %.1f eV | |Tr/Tm-1| %.1e'%tuple(rows[k])
    # entropy of elements after the shock has moved on by 15 per cent in mass, until the heat front is at m/1.3
    ch=[]
    for m in np.geomspace(1.5*fr[0]['mh'],.8*fr[-1]['msh'],80):
        a=[q for q in fr if q['msh']>m/.8 and q['mh']<m/1.3]
        if len(a)>2:
            v=np.array([np.mean([S(q,m*f) for f in(.985,.99,1.,1.01,1.015)]) for q in a]); ch.append((m,a[0]['t'],a[-1]['t'],v[-1]-v[0],np.ptp(v)))
    ch=np.array(ch); 
    for lo,hi in((0,.1),(.1,.5),(.5,2),(2,100)):
        w=(ch[:,1]>=lo)&(ch[:,1]<hi)
        if w.any(): out+='\n    shocked at %g-%g ns: change of ln Sigma until swallowed/end: median %+.5f, max|.| %.5f (n=%d)'%(lo,hi,np.median(ch[w,3]),np.abs(ch[w,3]).max(),w.sum())
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(2) as ex:
        for x in ex.map(job7,[(i,p) for i in(4,1,2,5,6,3) for p in('chi1000','2T','sn8')]): print(x,flush=True)
