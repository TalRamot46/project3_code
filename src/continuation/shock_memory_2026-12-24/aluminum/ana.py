import pickle,numpy as np
tq,R1=pickle.load(open('heard.pkl','rb')); _,R2=pickle.load(open('h2.pkl','rb')); R=[r for r in R1 if not r[0].startswith('t^')]+R2; R=[r for r in R if r[5]]
D=np.array([r[2] for r in R]); t1=np.array([r[3][0] for r in R]); t2=np.array([r[3][1] for r in R]); tm=.5*(t1+t2); print(len(R),'runs')
pk=np.array([r[4][tq<=b].max() for r,b in zip(R,t2)])
def fit(T,cols): X=np.c_[tuple([np.ones(D.size),np.log(D/35)]+cols)]; c,*_=np.linalg.lstsq(X,np.log(T),rcond=None); e=np.log(T)-X@c; return 100*np.sqrt(np.sum(e**2)/(D.size-X.shape[1])),100*(e.max()-e.min()),c,e
print('peak: T(D) only rms %.2f%% spread %.1f%%'%fit(pk,[])[:2],' T(D,t) rms %.2f%% spread %.1f%%'%fit(pk,[np.log(tm)])[:2])
for z in(.4,.5,.55,.6,.65,.7,.75,.8,.9,1.):
    T=np.array([np.interp(z*t,tq,r[4]) for r,t in zip(R,tm)]); a,b=fit(T,[]),fit(T,[np.log(tm)]); print('T at %.2f t: T(D) rms %.2f%% spread %.1f%% | T(D,t) rms %.2f%% spread %.1f%% coef %s'%(z,a[0],a[1],b[0],b[1],np.round(b[2],3)))
T=np.array([np.interp(.7*t,tq,r[4]) for r,t in zip(R,tm)]); e=fit(T,[np.log(tm)])[3]; e0=fit(pk,[np.log(tm)])[3]
for r,a,b in sorted(zip(R,e0,e),key=lambda x:x[0][0]): print('%-22s %.1f D %.1f  peak %+.1f%%  heard %+.1f%%'%(r[0],r[1],r[2],100*a,100*b))
