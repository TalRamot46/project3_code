import sys; sys.path.insert(0,'/home/claude/w'); from dyn import *
sys.path.append('/home/claude/w/thy'); os.chdir('/home/claude/w/thy'); import kin; from kin import series_lag,sigma_ratio; import json
D=json.load(open('/home/claude/w/p3/results/continuation/snapshot_and_combined_2026-12-24/final.json'))['teq']
b=lambda s:(1-s.P['om'])/(2-s.P['om'])
MAT={1:'Au',2:'Au',3:'Au',4:'Au',5:'Cu',6:'Al'}
def Fsim(i):                       # calculated by similarity solutions (follow-up), log-interpolated, constant below, power -2 above
    d=D[MAT[i]];q=np.array(d['q']);f=np.array(d['T2'])/100
    return lambda x:np.interp(np.log(x),np.log(q),f,left=f[0],right=0.)
Fcl=lambda p0,x0:(lambda x:p0/(1+x/x0)**2)
def ij(s,F,t):
    """j=dJ/J, i=dI/I at time t for a pressure deficit F(t/t_eq)"""
    ts=s.ts;q=-2*s.eta;x=s.equil(t);u=np.linspace(-45,0,9001);S=np.exp(u);f=F(np.maximum(x*np.exp(q*u),1e-12))
    tr=lambda y:np.trapezoid(y,u)
    return (1+ts)*tr(f*S**(1+ts)),(1+ts)*(2+ts)*tr(f*S**(1+ts)*(1-S))
def lag(s,F,t): return b(s)*ij(s,F,t)[1]
def dens(s,F,m_ms,t):              # density error of the element m/m_s(t)
    o=[]
    for z in m_ms:
        j,i=ij(s,F,t*z**(1/s.a)); o.append(2/s.P['g']*(j-(1+s.ts)/(2+s.ts)*i))
    return np.array(o)
if __name__=='__main__':
    for m in ('Au','Cu','Al'): print(m,[(round(a,2),round(c,1)) for a,c in zip(D[m]['q'],D[m]['T2'])][::3])
    # one closed form for the three metals, fitted to the CALCULATED deficit (no simulation)
    from scipy.optimize import least_squares
    X=np.geomspace(.3,60,40); f=lambda p:np.concatenate([Fcl(*p)(X)-Fsim(i)(X) for i in(1,5,6)]); r=least_squares(f,[.2,4.]); print('closed form',r.x,'rms',np.sqrt(np.mean(r.fun**2)),'max',abs(r.fun).max())
    p=r.x
    for i,T in ((1,(.2,2.,20.)),(3,(.2,2.)),(2,(.2,2.,20.)),(5,(.5,2.,50.)),(6,(.5,2.,50.)),(4,(2.,50.))):
        s=pv.Solution(i);T=np.array(T);Td=np.minimum(T,49. if i in(5,6) else T);l1=series_lag(i,'chi1000',Td);l2=series_lag(i,'2T',Td);R_=100*(1-(1-l2)/(1-l1)); R2=100*(l2-l1)
        g=run(s,s.G(.05),x0=.005); Fz=lambda x:np.array([g(max(y,.0052))[0] for y in np.atleast_1d(x)]) if np.ndim(x) else g(max(x,.0052))[0]
        # fast table
        xx=np.geomspace(.006,390,400);ff=np.array([g(y)[0] for y in xx]);Fz=lambda x,xx=xx,ff=ff:np.interp(np.log(x),np.log(xx),ff)
        print('T%d t'%i,T,'x',np.round(s.equil(T),1),'| run',np.round(R2,2),'| similarity F',np.round([100*lag(s,Fsim(i),t) for t in T],2),'| closed F',np.round([100*lag(s,Fcl(*p),t) for t in T],2),'| .2,4:',np.round([100*lag(s,Fcl(.2,4.),t) for t in T],2),'| one-zone',np.round([100*lag(s,Fz,t) for t in T],2),'| .25x^-2/3',np.round(25*s.equil(T)**(-2/3),2))
    k=lambda s:(1+s.ts)/(-2*s.eta)
    for i in (1,2,3,5,6):
        s=pv.Solution(i);K=k(s);c=b(s)*(2+s.ts)*K*p[0]*p[1]**K*np.pi*(1-K)/np.sin(np.pi*K); print('asymptotic coefficient T%d k=%.3f c=%.3f'%(i,K,c))
