/* Lagrangian hydro of the shocked target driven at a moving heat front: tables ln t -> ln p_abl, ln m_f.
   p_plus = p_abl - k m_f du_f/dt - C mdot_f^2 V_plus ; swept cells are removed with their momentum. rho0 x^-om ; gamma */
#include <math.h>
#include <stdlib.h>
typedef double D;
static D itp(int n,const D*x,const D*y,D q){int lo=0,hi=n-1;if(q<=x[0])return y[0]+(q-x[0])*(y[1]-y[0])/(x[1]-x[0]);if(q>=x[n-1])return y[n-1];while(hi-lo>1){int m=(lo+hi)/2;if(x[m]<=q)lo=m;else hi=m;}return y[lo]+(q-x[lo])/(x[hi]-x[lo])*(y[hi]-y[lo]);}
int run(int N,const D*mn,D rho0,D om,D g,D k,D Cj,int nt,const D*lt,const D*lp,const D*lm,D t0,int nout,const D*tout,D*out){
 D r=g-1;D*b=calloc(9*(N+2),8);D*dm=b,*v=b+(N+2),*e=v+(N+2),*p=e+(N+2),*q=p+(N+2),*x=q+(N+2),*u=x+(N+2);
 for(int i=0;i<N;i++)dm[i]=mn[i+1]-mn[i];for(int j=0;j<=N;j++)x[j]=pow(mn[j]*(1-om)/rho0,1/(1-om));for(int i=0;i<N;i++){v[i]=(x[i+1]-x[i])/dm[i];}
 D t=t0,pp=exp(itp(nt,lt,lp,log(t0)));for(int i=0;i<N;i++){p[i]=1e-9*pp;e[i]=p[i]*v[i]/r;}
 int F=0,io=0,S=5;D dt=1e-4*t,dto=dt,uf=0,af=0,ppl=pp;long st=0;
 while(io<nout){ if(st++>40000000)return 2; D dtc=1e99;for(int i=F;i<N;i++){D pm=p[i]+q[i],dx=x[i+1]-x[i],cs=sqrt(g*pm*v[i]+1e-300),du=u[i+1]-u[i];D h=dx/(cs+2*fmax(-du,0));if(h<dtc)dtc=h;if(i>S+30)break;}
  D dn=fmin(.35*dtc,fmin(1.05*dt,.005*t));if(t+dn>tout[io])dn=fmax(tout[io]-t,1e-300);dt=dn;D dth=.5*(dt+dto);
  D l=log(t),pa=exp(itp(nt,lt,lp,l)),mf=exp(itp(nt,lt,lm,l)),md=mf/t*(itp(nt,lt,lm,l+.01)-itp(nt,lt,lm,l-.01))/.02;
  while(F<N-4&&.5*(mn[F]+mn[F+1])<mf){F++;}
  if(S<F+5)S=F+5;
  D Vp=1.5*v[F]-.5*v[F+1]; if(!(Vp>.5*v[F]&&Vp<2*v[F]))Vp=v[F];
  ppl=pa-k*mf*af-Cj*md*md*Vp; if(ppl<.2*pa)ppl=.2*pa;
  int lim=S+60<N?S+60:N; D m0=.5*dm[F]+0*(mn[F]-mf); u[F]-=dth*(p[F]+q[F]-ppl)/m0;for(int j=F+1;j<lim;j++)u[j]-=dth*(p[j]+q[j]-p[j-1]-q[j-1])/(.5*(dm[j]+dm[j-1]));
  D un=.5*(u[F]+u[F+1]); {D a=(un-uf)/dt; D w=fmin(1.,dt/(.02*t)); af+=w*(a-af); uf=un;}
  for(int j=F;j<=lim&&j<=N;j++)x[j]+=dt*u[j];t+=dt;
  for(int i=F;i<lim;i++){D vo=v[i];v[i]=(x[i+1]-x[i])/dm[i];D du=u[i+1]-u[i],qn=0;if(du<0){D rh=2/(v[i]+vo),cs=sqrt(g*p[i]*vo);qn=rh*(1.5*du*du-.15*cs*du);}q[i]=qn;D dv=v[i]-vo;e[i]=(e[i]-(.5*p[i]+qn)*dv)/(1+.5*r*dv/v[i]);p[i]=r*e[i]/v[i];}
  while(S<N-5&&p[S]>1e-3*ppl)S++; dto=dt; if(!(p[F]==p[F]))return 1;
  while(io<nout&&t>=tout[io]*(1-1e-12)){D pk=0;for(int j=S;j>F;j--){if(p[j]>pk)pk=p[j];else if(p[j]<.98*pk&&pk>.2*ppl)break;}int s=S;while(s>F&&p[s]<.5*pk)s--;D c0=.5*(mn[s]+mn[s+1]),c1=.5*(mn[s+1]+mn[s+2]);D*o=out+7*io;o[0]=t;o[1]=c0+(p[s]-.5*pk)/(p[s]-p[s+1])*(c1-c0);o[2]=ppl;o[3]=pa;o[4]=Vp;o[5]=uf;o[6]=mf;io++;}
 } free(b);return 0;}
