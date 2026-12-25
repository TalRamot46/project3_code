import sys; sys.path.insert(0,'/home/claude/w'); from chain import *
import warnings; warnings.filterwarnings('ignore')
from kin import Run,hist,I
from mom import dbl
from scipy.integrate import solve_ivp
def r4(a,n=4):
    a=np.asarray(a,float); return [None if not np.isfinite(v) else float('%.*g'%(n,v)) for v in a.ravel()]
HEV=pv.HEV_K; out={'tests':{},'omega':{}}
R=pickle.load(open('/home/claude/w/phi_runs.pkl','rb')); N=pickle.load(open('/home/claude/w/dens_runs.pkl','rb'))
def Tsol(P,rho,p): return (p/((P['g']-1)*P['f']*rho**(1-P['mu'])))**(1/P['be'])
YS=np.concatenate([np.geomspace(1e-4,.05,14)[:-1],np.linspace(.05,1,39)])
for i in range(1,7):
    s=pv.Solution(i);P=s.P;late=20. if i<3 else 50.
    d=dict(ts=s.ts,om=P['om'],a=s.a,g=P['g'],be=P['be'],mu=P['mu'],al=P['al'],la=P['la'],tau=P['tau'],q=-2*s.eta,x1=float(s.equil(1.)),G05=float(s.G(.05)),OD1=float(s.depth(1.)),nm=-s.cm,nv=-s.cv,mf1=s.mf1,ms1=s.ms1,late=late,B1=float(bathB(s,1.)),pf1=s.psh)
    d['Py']=r4(YS,5); d['P']=r4([s.sh(y*s.xs)[2] for y in YS],6); d['Uy']=r4([s.sh(y*s.xs)[1]/s.sh(s.xs)[1] for y in YS],5)
    ys=np.array([.003,.01,.03,.05,.1,.2,.3,.4,.5,.6,.7,.8]);d['Gy']=r4(ys);d['G']=r4([s.G(y) for y in ys]);d['xrel']=r4([s.equil(1.,y)/s.equil(1.) for y in ys])
    lo={1:.03,2:.08,3:.03,4:.6,5:.08,6:.15}[i];hi={1:19.,2:19.,3:1.95,4:49.,5:49.,6:49.}[i];t=np.geomspace(lo,hi,26);d['lt']=r4(t);d['l1']=r4(series_lag(i,'chi1000',t));d['l2']=r4(series_lag(i,'2T',t))
    if i in R: k=(R[i]['x']>(.9 if i==1 else .25))&(R[i]['x']<130);d['fx']=r4(R[i]['x'][k]);d['fy']=r4(R[i]['phi'][k])
    d['dens']={}
    for T in (2.,late):
        if (i,T) in N:
            X,Y=N[(i,T)];k=X<(.87 if i==6 else .9);X,Y=X[k],Y[k];z=np.geomspace(X.min(),X.max(),60);d['dens']['%g'%T]=[r4(z),r4(np.interp(z,X,Y))]
    d['prof']={}
    for T in (2.,late):
        mf,ms=s.mf(T),s.ms(T);m=np.unique(np.r_[np.geomspace(4e-3*mf,.97*mf,48),np.geomspace(1.02*mf,.8*ms,52) if mf<.7*ms else np.linspace(1.02*mf,.8*ms,52),np.linspace(.8*ms,1.03*ms,46)]);c={}
        rho,u,p=s.profile(m,T);c['sol']=[r4(rho),r4(p/1e12),r4(u/1e5),r4(Tsol(P,rho,p))]
        for ph,nm in (('chi1000','1T'),('2T','2T'),('sn8','SN')):
            try: r=Run(i,ph)
            except Exception as e: print(i,ph,e);continue
            if r.t[-1]<.97*T: continue
            q=r.at(T); 
            sc=(T/q['t'])**s.a
            def sm(k):
                y=q[k].copy();M=q['mc']*sc;w=np.where((M>1.12*mf)&(M<.96*ms))[0]
                if len(w)>60:
                    n=21;z=np.pad(y[w],n//2,mode='edge');y[w]=np.convolve(z,np.ones(n)/n,'valid')
                return y
            f=lambda k:np.interp(m,q['mc']*sc,sm(k)); print(i,T,nm,'t=%.3f'%q['t'],end=' | ')
            w=m<q['mc'].max()*sc; c[nm]=[r4(np.where(w,f('rho'),np.nan)),r4(np.where(w,f('p')*(T/q['t'])**s.ts/1e12,np.nan)),r4(np.where(w,f('u')/1e5,np.nan)),r4(np.where(w,f('T_material')/HEV,np.nan))]
        print(); d['prof']['%g'%T]=dict(m=r4(m*1e3),mf=mf*1e3,ms=ms*1e3,c=c)
    out['tests'][i]=d
# parity: lag from the front pressures alone against the lag of the runs
def pair(i,T,a,b_):
    s=pv.Solution(i);e=b(s);pf=lambda t:s.psh*np.asarray(t)**s.ts;q={}
    for ph in(a,b_):
        t,m,p=hist(i,ph);q[ph]=(t,p)
        if t[-1]<.97*T: return None
    t0=max(q[a][0][0],q[b_][0][0],1e-3 if i!=4 else .3);f={}
    for ph in(a,b_): t,p=q[ph];k=t>=t0;f[ph]=I(t[k],p[k],pf)
    A=dbl(f[a],T,1e-6*T if i!=4 else .3,2500);B=dbl(f[b_],T,1e-6*T if i!=4 else .3,2500);return 100*(1-(A[0]/B[0])**e)
par=[];from base import path
for i,T in((1,2.),(2,2.),(3,2.),(4,2.),(5,2.),(6,2.),(1,20.),(2,20.),(3,50.),(4,50.),(5,50.),(6,50.)):
    s=pv.Solution(i);E={}
    for ph in('chi1000','2T','sn8'):
        try:E[ph]=pv.errors(s,path(i,ph),T)
        except Exception as x:E[ph]=None
    for n,a,b_ in(('eq','2T','chi1000'),('tr','sn8','2T')):
        if E[a] is None or E[b_] is None: continue
        try:r=pair(i,T,a,b_)
        except Exception as x: print(i,T,n,repr(x)[:80]);r=None
        if r is not None: par.append([i,T,n,round(100*(E[a][0]-E[b_][0]),3),round(r,3)])
oz={}
xg=np.geomspace(.25,60,40)
for i in (1,5,6):
    s=pv.Solution(i);g=run(s,s.G(.05),x0=.005);oz[i]=r4([g(y)[0] for y in xg])
out['oz']=dict(x=r4(xg),y=oz)
for i in (1,2,3,5,6):
    s=pv.Solution(i);k=(1+s.ts)/(-2*s.eta);print('T%d k %.3f C %.3f'%(i,k,b(s)*(2+s.ts)*k*.2*4**k*np.pi*(1-k)/np.sin(np.pi*k)))
out['parity']=par; print(par)
# pressure profile of the shocked region as a function of omega
def shock(ts,om,r):
    a=(ts+2)*(1-om)/(2-om);b_=(1+r)*a;c1=om*(ts+2)/(2-om);c2=(om+ts)/(2-om);c3=ts+(1+r)*c1
    def rhs(x,q):
        v,u,p=q;d=a**3*x**2*v-b_*p
        return [v*(c1*a**2*x*v-c2*a*u-c3*p/x)/d,v*(c3*a*p-c1*b_*p+c2*a**2*x*u)/d,p*(-c1*a*b_*x*v+c2*b_*u+c3*a**2*x*v)/d]
    def shot(xs,full=False):
        v=r/(r+2)*((1-om)*xs)**(om/(1-om));u=2/r*a*xs*v;q=solve_ivp(rhs,[xs,xs*1e-7],[v,u,r*u*u/(2*v)],rtol=1e-10,atol=1e-14,method='LSODA',dense_output=full);return q.sol if full else q.y[2,-1]-1
    g=np.geomspace(.2,8,60);f=[shot(x) for x in g];k=[j for j in range(59) if f[j]*f[j+1]<0][0];xs=brentq(shot,g[k],g[k+1],xtol=1e-12);S=shot(xs,True)
    y=np.linspace(0.002,1,41);return a,[float(S(z*xs)[2]) for z in y],[float(S(z*xs)[1]/S(xs)[1]) for z in y]
for nm,ts in (('au',pv.Solution(1).ts),('t2',pv.Solution(2).ts)):
    L=[]
    for om in np.round(np.arange(-.6,.7001,.05),2):
        a,p,u=shock(ts,om,.25);L.append([float(om),round(a,5),r4(p,5),r4(u,4)])
    out['omega'][nm]=dict(ts=ts,L=L); print(nm,[(l[0],round(l[2][-1],3)) for l in L][::4])
json.dump(out,open('/home/claude/g/tests.json','w'),separators=(',',':')); print(os.path.getsize('/home/claude/g/tests.json'))
