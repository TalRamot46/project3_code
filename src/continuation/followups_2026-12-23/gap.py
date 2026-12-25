from lagc import *; from exact import Exact,Fr
import scipy.integrate as si
KEV=1.160451812e4; t=.25; T0=100*KEV*t**(10/23); out={}
h=heat_solve(au_heat_kwargs(10/23),0.0); Lu=LL(h,1.0,.25e-9); w=Wave(h,Lu*1000,lamP=h.lambdap,alphaP=h.alpha,rtol=1e-9).solve(h.xsi_f,h.Pf,tol=1e-8); yy=np.concatenate([np.exp(np.linspace(np.log(.01),np.log(.5),80)),1-np.exp(np.linspace(np.log(.5),np.log(.004),80))[1:]]); Y=w.prof(yy); th=(1-w.theta(Y)/Y[:,4]**.25)*1000; out['y']=yy.tolist(); out['slaved']=th.tolist()
e=Exact(Fr(10,23),2.0).solve(); Vp,Up,Pp=e.best[4]; j=-e.f.c*e.xif; k,b,R=e.f.k,e.f.beta,e.f.r; Pm=Pp+j*j*Vp; P=lambda V:Pm-j*j*V; T4=lambda V:(P(V)*V**k)**(4/b); H=lambda V:(1+1/R)*(P(V)*V-Pp*Vp)+.5*j*j*(V*V-Vp*Vp); dH=lambda V:(1+1/R)*(Pm-2*j*j*V)+j*j*V
def pre(chi):
    L=Lu*chi; K=lambda V:4*j*j*H(V)*dH(V)/(b*V**h.lambdap*L*V**(-h.lambdap)); dT4=lambda V:(T4(V*(1+1e-6))-T4(V*(1-1e-6)))/(2e-6*V); d=1e-5*Vp; h1=dH(Vp); B=dT4(Vp); K1=4*j*j*h1/(b*L); A=.5*(B+np.sqrt(B*B+4*K1*h1)); g0=(A-B)*d
    f=lambda s,z:[ (lambda V,g:(K(V)/g-dT4(V))*(V-Vp)/g)(Vp+np.exp(s),np.exp(z[0])) ]; s=np.linspace(np.log(d),np.log(1.2),600); q=si.solve_ivp(f,(s[0],s[-1]),[np.log(g0)],method='LSODA',t_eval=s,rtol=1e-9); V=Vp+np.exp(q.t); Th=T4(V)**.25; return Th,((np.exp(q.y[0])+T4(V))/T4(V))**.25
for c in(100,10,3,1,.3):
    d=np.load('runs2T/line_G1_2.0_r0.25_N1000_chi%g.npz'%c); m=d['m']; mc=m-.5*np.diff(m,prepend=0.0); mh=float(d['mh']); T,Tr=d['T'],d['Tr']; mfit=e.xif*e.ms*t**(31/23)
    ii=(mc<1.05*mfit); sg=1-T/Tr; Th,ra=pre(c); out['%g'%c]=dict(y=(mc[ii]/mfit).tolist(),gap=sg[ii].tolist(),T=(T[ii]/T0).tolist(),Tr=(Tr[ii]/T0).tolist(),pT=Th.tolist(),pr=ra.tolist())
    q=np.array([.1,.3,.5,.7,.85,.95]); a=np.interp(q,mc/mfit,sg); print('ok',c,'gap sim/slaved',np.round(a/(np.interp(q,yy,th)/c),3),end=' '); i=np.searchsorted(-T/T0,-np.array([.7,.5,.4,.3,.2,.15])); tr=[(float(np.interp(-x,-(T/T0)[(mc>.5*mfit)&(mc<1.2*mfit)],(Tr/T)[(mc>.5*mfit)&(mc<1.2*mfit)])),float(np.interp(x,Th,ra))) for x in(.7,.6,.5,.4,.3,.2,.15)]; print('Tr/Tm sim,prec',[(round(a,3),round(b,3)) for a,b in tr],flush=True)
json.dump(out,open('gap.json','w'))
