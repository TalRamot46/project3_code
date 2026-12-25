/* 1-D Lagrangian radiation hydrodynamics, slab.  Gray; radiation = diffusion (f=1/3, Marshak or Dirichlet) or quasi-steady S_N transport through
   a variable Eddington factor (exact angular moments from a sweep each step).  Units: cm, g, ns, HeV.  Energy erg -> all energies in erg/g etc. scaled by 1e18 (cm^2/ns^2).
   e = f T^b v^mu ; p = r e/v ; kap = k0 T^-al v^-lam * (m/mref)^-n ; kapP = chi*kap.  Mesh logarithmic in mass, scale invariant. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#define MA 32
static double A_RAD=1.3718e10*1e-18, C=29.9792458; /* a[g/(cm ns^2)/HeV^4], c[cm/ns] */
typedef double D;
static void gl(int n,D*x,D*w){for(int i=0;i<n;i++){D z=cos(M_PI*(i+.75)/(n+.5)),p1,p2,pp;for(int it=0;it<100;it++){p1=1;p2=0;for(int j=0;j<n;j++){D p3=p2;p2=p1;p1=((2*j+1)*z*p2-j*p3)/(j+1);}pp=n*(z*p1-p2)/(z*z-1);D dz=p1/pp;z-=dz;if(fabs(dz)<1e-15)break;}x[i]=.5*(1+z);w[i]=1/((1-z*z)*pp*pp);}}
static int nd_=0;static double td_[4096],Td_[4096];
void setdrive(int n,double*t,double*T){nd_=n;for(int i=0;i<n;i++){td_[i]=t[i];Td_[i]=T[i];}}
static double drv(double t,double tau){if(!nd_)return pow(t,tau);if(t<=td_[0])return Td_[0];if(t>=td_[nd_-1])return Td_[nd_-1];int a=0,b=nd_-1;while(b-a>1){int c=(a+b)/2;if(td_[c]<=t)a=c;else b=c;}return Td_[a]+(Td_[b]-Td_[a])*(t-td_[a])/(td_[b]-td_[a]);}
/* par: 0 f 1 b 2 mu 3 r 4 k0 5 al 6 lam 7 n 8 mref 9 chi 10 rho0 11 Ts 12 tau 13 Bb 14 etab 15 mode(0 Dirichlet diffusion,1 Marshak diffusion,2 transport) 16 T0 17 t0 18 t1 19 cfl 20 q2 21 q1 22 dTmax 23 nang(half) 24 rt(1: include d(Ev)/dt) 25 frontT(frac) 26 om 27 Rad pressure */
int run(const D*P,int N,const D*mn,int nout,const D*tout,D*out,int nprof,const D*tprof,D*prof,D*info){
  D f=P[0],b=P[1],mu=P[2],r=P[3],k0=P[4],al=P[5],lam=P[6],nn=P[7],mref=P[8],chi=P[9],rho0=P[10],Ts0=P[11],tau=P[12],Bb=P[13],etab=P[14],T0=P[16],t=P[17],tend=P[18],cfl=P[19],q2=P[20],q1=P[21],dTm=P[22],fT=P[25],om=P[26];int mode=(int)P[15],na=(int)P[23],rt=(int)P[24];
  D r2=P[27];D*rc=calloc(N+2,8);for(int i=0;i<N;i++)rc[i]=r2>0?r2:r;D *a=calloc(40*(N+2),8);D*dm=a,*v=a+(N+2),*e=v+(N+2),*T=e+(N+2),*E=T+(N+2),*p=E+(N+2),*q=p+(N+2),*x=q+(N+2),*u=x+(N+2),*kg=u+(N+2),*kap=kg+(N+2),*fe=kap+(N+2),*vo=fe+(N+2),*Rr=vo+(N+2),*Am=Rr+(N+2),*yy=Am+(N+2),*aa=yy+(N+2),*bb=aa+(N+2),*cc=bb+(N+2),*dd=cc+(N+2),*Df=dd+(N+2),*mc=Df+(N+2),*Jm=mc+(N+2),*Km=Jm+(N+2),*Evo=Km+(N+2),*r0=Evo+(N+2),*dE=r0+(N+2),*src=dE+(N+2);
  D xm[MA],wm[MA];gl(na,xm,wm);
  for(int i=0;i<N;i++){dm[i]=mn[i+1]-mn[i];mc[i]=.5*(mn[i]+mn[i+1]);}
  /* initial density rho0 x^-om : m = rho0 x^(1-om)/(1-om) */
  for(int j=0;j<=N;j++)x[j]=pow(mn[j]*(1-om)/rho0,1/(1-om));
  for(int i=0;i<N;i++){v[i]=(x[i+1]-x[i])/dm[i];r0[i]=1/v[i];T[i]=T0;e[i]=f*pow(T0,b)*pow(v[i],mu);p[i]=rc[i]*e[i]/v[i];E[i]=A_RAD*T0*T0*T0*T0;fe[i]=1./3;kg[i]=nn!=0?pow(mc[i]/mref,-nn):1;Evo[i]=E[i]*v[i];}
  D bs=.5,as=.5,fs=1./3;int hot=4,io=0,ip=0;long st=0;D dt=1e-4*t,dto=dt,Es=0,F0=0,Eabs=0;long nit=0;
  while(t<tend*(1-1e-12)){
    /* dt */
    D dtc=1e99;int ntop=hot+40;for(int i=0;i<N;i++){D pm=p[i]+q[i];if(i&&p[i-1]+q[i-1]>pm)pm=p[i-1]+q[i-1];D dx=x[i+1]-x[i],cs=sqrt((1+rc[i])*pm*v[i]+1e-30),du=u[i+1]-u[i];D h=dx/(cs+2*fmax(-du,0));if(h<dtc)dtc=h; if(i>ntop&&p[i]<1e-6*p[hot>2?hot-2:0]&&i>10&&fabs(u[i])<1e-12)break;}
    D dn=fmin(cfl*dtc,fmin(1.05*dt,dTm*t));if(io<nout&&t+dn>tout[io])dn=fmax(tout[io]-t,1e-15);int prf=0;if(ip<nprof&&t+dn>=tprof[ip]){dn=fmax(tprof[ip]-t,1e-15);prf=1;}
    if(t+dn>tend)dn=tend-t; dt=dn;D dth=.5*(dt+dto);
    /* velocity */
    u[0]-=dth*(p[0]+q[0])/(.5*dm[0]);for(int j=1;j<N;j++)u[j]-=dth*(p[j]+q[j]-p[j-1]-q[j-1])/(.5*(dm[j]+dm[j-1]));u[N]=0;
    for(int j=0;j<=N;j++)x[j]+=dt*u[j];t+=dt;
    if(r2>0){D Tsw=.25*Ts0*drv(t,tau);for(int i=0;i<N;i++)if(rc[i]!=r&&T[i]>Tsw){rc[i]=r;}}
    for(int i=0;i<N;i++){vo[i]=v[i];v[i]=(x[i+1]-x[i])/dm[i];D du=u[i+1]-u[i];D qn=0;if(du<0){D rh=2/(v[i]+vo[i]),cs=sqrt((1+rc[i])*p[i]*vo[i]);qn=rh*(q2*du*du-q1*cs*du);}q[i]=qn;
      D dv=v[i]-vo[i];Am[i]=1+.5*rc[i]*dv/v[i];Rr[i]=e[i]-(.5*p[i]+qn)*dv;}
    /* radiation on 0..M-1 */
    int M=hot+60;if(M>N)M=N;D Ts=Ts0*drv(t,tau),Tb4=A_RAD*pow(Ts,4)*(1+Bb*pow(t,etab));
    for(int i=0;i<M;i++){kap[i]=k0*exp(-al*log(T[i])-lam*log(v[i]))*kg[i];}
    for(int i=0;i<M-1;i++){D T4=.5*(pow(T[i],4)+pow(T[i+1],4)),kf=k0*pow(T4,-al/4)*pow((dm[i]*v[i]+dm[i+1]*v[i+1])/(dm[i]+dm[i+1]),-lam)*.5*(kg[i]+kg[i+1]);Df[i]=C/(.5*(dm[i]+dm[i+1])*kf);}
    D Ds=C/(.5*dm[0]*kap[0]);if(T[0]<.3*Ts)Ds=C/(.5*dm[0]*k0*pow(.5*(pow(T[0],4)+Tb4/A_RAD),-al/4)*pow(v[0],-lam)*kg[0]);
    int outer=mode==2?2:1;
    for(int ou=0;ou<outer;ou++){
      if(mode==2){ /* sweep */
        for(int i=0;i<M;i++){Jm[i]=Km[i]=0;D y=A_RAD*pow(T[i],4);src[i]=.5*C*y;} /* I per mu, isotropic: cE = int I dmu, so I=cE/2 ; Kirchhoff S = c a T^4/2 */
        D Jout=0,Es2=0,Ks=0;
        for(int k=0;k<na;k++){D m=xm[k],w=wm[k],I=.5*C*Tb4;Es2+=w*I;Ks+=w*m*m*I;for(int i=0;i<M;i++){D d=kap[i]*dm[i]/m,ex=d>40?0:exp(-d),g=d<1e-5?1-.5*d:(1-ex)/d;D av=src[i]+(I-src[i])*g;Jm[i]+=w*av;Km[i]+=w*m*m*av;I=src[i]+(I-src[i])*ex;}
          I=src[M-1];for(int i=M-1;i>=0;i--){D d=kap[i]*dm[i]/m,ex=d>40?0:exp(-d),g=d<1e-5?1-.5*d:(1-ex)/d;D av=src[i]+(I-src[i])*g;Jm[i]+=w*av;Km[i]+=w*m*m*av;I=src[i]+(I-src[i])*ex;}
          Jout+=w*m*I;Es2+=w*I;Ks+=w*m*m*I;}
        for(int i=0;i<M;i++)fe[i]=Km[i]/Jm[i];fs=Ks/Es2;as=.25;bs=Jout/Es2;}
      /* boundary: F0 = C*as*Tb4 - C*bs*Es ; F0 = Ds*(fs*Es - f0*E0) (mode 0: Es = Ts^4) */
      D g0,h0; /* F0 = h0 - g0*E0 */
      if(mode==0){Es=A_RAD*pow(Ts,4)*(1+Bb*pow(t,etab));h0=Ds*fe[0]*Es;g0=Ds*fe[0];}
      else {D den=Ds*fs+C*bs;h0=Ds*fs*C*as*Tb4/den;g0=C*bs*Ds*fe[0]/den;}
      for(int it=0;it<60;it++){D mx=0;nit++;
        for(int i=0;i<M;i++){ /* solve A f T^b v^mu + dt c kP a T^4 = R + dt c kP E for y */
          D kc=dt*C*kap[i]*chi,RH=Rr[i]+kc*E[i],cv=Am[i]*f*pow(v[i],mu),TT=T[i];if(RH<=0)RH=1e-30;
          for(int n=0;n<50;n++){D Tb=pow(TT,b),T3=TT*TT*TT,F=cv*Tb+kc*A_RAD*T3*TT-RH,dF=b*cv*Tb/TT+4*kc*A_RAD*T3;D dT=-F/dF;if(TT+dT<.2*TT)dT=-.8*TT;if(TT+dT>5*TT)dT=4*TT;TT+=dT;if(fabs(dT)<1e-13*TT)break;}
          D eT=cv*pow(TT,b);yy[i]=TT;D dedT=b*eT/TT,dydT=4*A_RAD*TT*TT*TT;D dT=kc/(dedT+kc*dydT);
          D H=(eT-Rr[i])/dt*dm[i],dH=dedT*dT/dt*dm[i];if(rt){H+=dm[i]*(E[i]*v[i]-Evo[i])/dt;dH+=dm[i]*v[i]/dt;}
          D Fl=i?Df[i-1]*(fe[i-1]*E[i-1]-fe[i]*E[i]):h0-g0*E[0],Fr=i<M-1?Df[i]*(fe[i]*E[i]-fe[i+1]*E[i+1]):0;
          dd[i]=Fl-Fr-H;aa[i]=i?-Df[i-1]*fe[i-1]:0;cc[i]=i<M-1?-Df[i]*fe[i+1]:0;bb[i]=dH+(i?Df[i-1]*fe[i]:g0)+(i<M-1?Df[i]*fe[i]:0);}
        for(int i=1;i<M;i++){D w=aa[i]/bb[i-1];bb[i]-=w*cc[i-1];dd[i]-=w*dd[i-1];}
        dE[M-1]=dd[M-1]/bb[M-1];for(int i=M-2;i>=0;i--)dE[i]=(dd[i]-cc[i]*dE[i+1])/bb[i];
        for(int i=0;i<M;i++){D n=E[i]+dE[i];if(n<.1*E[i])n=.1*E[i];if(n>1.5*Tb4)n=1.5*Tb4<E[i]?E[i]:1.5*Tb4;D s=fabs(n-E[i])/(n+1e-6*Tb4);if(s>mx)mx=s;E[i]=n;}
        if(mx<1e-9)break;}
      if(mode!=0)Es=(C*as*Tb4+Ds*fe[0]*E[0])/(Ds*fs+C*bs);F0=h0-g0*E[0];
      if(ou==outer-1)for(int i=0;i<M;i++){D kc=dt*C*kap[i]*chi,RH=Rr[i]+kc*E[i],cv=Am[i]*f*pow(v[i],mu),TT=yy[i];if(RH<=0)RH=1e-30;for(int n=0;n<50;n++){D Tb=pow(TT,b),T3=TT*TT*TT,F=cv*Tb+kc*A_RAD*T3*TT-RH,dF=b*cv*Tb/TT+4*kc*A_RAD*T3;D dT=-F/dF;if(TT+dT<.2*TT)dT=-.8*TT;if(TT+dT>5*TT)dT=4*TT;TT+=dT;if(fabs(dT)<1e-13*TT)break;}T[i]=TT;e[i]=f*pow(TT,b)*pow(v[i],mu);p[i]=rc[i]*e[i]/v[i];Evo[i]=E[i]*v[i];}
      else for(int i=0;i<M;i++){if(ou==0&&0)T[i]=yy[i];}
    }
    for(int i=M;i<N;i++){e[i]=Rr[i]/Am[i];p[i]=rc[i]*e[i]/v[i];T[i]=pow(e[i]/(f*pow(v[i],mu)),1/b);E[i]=A_RAD*pow(T[i],4);Evo[i]=E[i]*v[i];}
    Eabs+=F0*dt;
    {int h=0;for(int i=0;i<M;i++)if(E[i]>1e-4*Tb4)h=i;if(h>hot)hot=h;}
    dto=dt;st++;
    if(!(x[1]>x[0])||!(T[0]==T[0])){info[0]=st;info[1]=t;free(a);return 1;}
    while(io<nout&&t>=tout[io]*(1-1e-12)){ D*o=out+12*io;D Th=fT*Ts;int h=M-1;while(h>0&&T[h]<Th)h--; D mh=mc[h]+(T[h]-Th)/(T[h]-T[h+1])*(mc[h+1]-mc[h]);
        /* front pressure: mean p over the cells 1.05..1.25 mh ; shock: half of the pressure at the last maximum */
        D sp=0,sw=0;for(int i=h;i<N&&mc[i]<1.25*mh;i++)if(mc[i]>1.05*mh){sp+=p[i]*dm[i];sw+=dm[i];} D pf=sw>0?sp/sw:0;
        int i=N-1;while(i>0&&u[i]<1e-9*fabs(u[h]))i--;D pk=0;for(int j=i;j>h;j--){if(p[j]>pk)pk=p[j];else if(p[j]<.98*pk&&pk>.2*pf)break;}
        int s=i;while(s>0&&p[s]<.5*pk)s--;D ms=mc[s]*pow(mc[s+1]/mc[s],(p[s]-.5*pk)/(p[s]-p[s+1]));
        D L=0,E1=0;for(int j=0;j<=h;j++){L+=kap[j]*dm[j];}for(int j=0;j<N;j++)E1+=dm[j]*(e[j])+.5*(j?.5*(dm[j]+dm[j-1]):.5*dm[0])*u[j]*u[j];
        o[0]=t;o[1]=mh;o[2]=ms;o[3]=pf;o[4]=L;o[5]=T[0];o[6]=Es;o[7]=F0;o[8]=E1;o[9]=Eabs;o[10]=pk;{int j=0;D half=.5*mh;while(mc[j]<half)j++;o[11]=T[j]/pow(E[j]/A_RAD,.25);}io++;}
    if(prf){D*o=prof+9*N*ip;for(int i=0;i<N;i++){D*w=o+9*i;w[0]=mc[i];w[1]=1/v[i];w[2]=p[i];w[3]=.5*(u[i]+u[i+1]);w[4]=T[i];w[5]=pow(E[i]/A_RAD,.25);w[6]=fe[i];w[7]=.5*(x[i]+x[i+1]);w[8]=r0[i];}ip++;}
  }
  info[0]=st;info[1]=t;info[2]=nit;free(a);return 0;}
