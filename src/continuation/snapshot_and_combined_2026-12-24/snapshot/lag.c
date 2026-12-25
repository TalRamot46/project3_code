/* planar Lagrangian hydro, cold matter, rho0(m) ~ x^-om; drive p(t) at the moving mass mb(t) (swept cells are dropped with their momentum).
   EOS: type 0 ideal gas (g); type 1 Mie-Grueneisen on the Hugoniot Us=c0+s u with Gamma/v=const=G.
   Records p at nrec fixed masses and the shock mass at every output time. */
#include <math.h>
#include <stdlib.h>
typedef double D;
static D c0,s_,r0_,G_;static void H(D v,D*p,D*e,D*dp,D*de){D n=1-v*r0_;if(n<=0){*p=r0_*c0*c0*n;*e=*p*n/r0_/2;*dp=-r0_*r0_*c0*c0;*de=-r0_*c0*c0*n;return;}D q=1-s_*n;if(q<.02)q=.02;*p=r0_*c0*c0*n/(q*q);D dpn=r0_*c0*c0*(1+s_*n)/(q*q*q);*e=*p*n/r0_/2;*dp=-r0_*dpn;*de=-(dpn*n+*p)/2;}
static D P(int ty,D g,D v,D e){if(!ty)return (g-1)*e/v;D p,E,a,b;H(v,&p,&E,&a,&b);return p+G_*(e-E);}
static D C2(int ty,D g,D v,D p){if(!ty)return g*p/v;D q,E,a,b;H(v,&q,&E,&a,&b);D c=-(a-G_*b-G_*p);return c>1e-300?c:1e-300;} /* (rho c)^2 */
int lag(int N,const D*M,int ty,const D*eos,D rho0,D om,D t0,D T,int nt,const D*lp,const D*lm,D cfl,D qq,D ql,int nrec,const D*mr,int no,const D*to,D*rec,D*ms,D*rhoo,D*po,D*uo){
 D g=eos[0];c0=eos[1];s_=eos[2];G_=eos[3]*rho0;r0_=rho0;D*b=calloc(8*(N+2),8),*x=b,*u=x+N+2,*v=u+N+2,*e=v+N+2,*p=e+N+2,*q=p+N+2,*dm=q+N+2;int i,k=0,io=0,top=12;D lt0=log(t0),dl=(log(T)-lt0)/(nt-1);
 for(i=0;i<=N;i++)x[i]=pow((1-om)*M[i]/rho0,1/(1-om));for(i=0;i<N;i++){dm[i]=M[i+1]-M[i];v[i]=(x[i+1]-x[i])/dm[i];e[i]=0;p[i]=0;}
 D t=t0,dt=1e-3*t0,dto=dt;long ns=0;
 while(io<no){D z=(log(t)-lt0)/dl;int iz=(int)z;if(iz<0)iz=0;if(iz>nt-2)iz=nt-2;D f=z-iz,pf=exp(lp[iz]+f*(lp[iz+1]-lp[iz])),mb=exp(lm[iz]+f*(lm[iz+1]-lm[iz]));while(k<N-3&&.5*(M[k]+M[k+1])<mb)k++;if(top<k+12)top=k+12;
  int L=top+30<N?top+30:N;D dc=1e300;for(i=k;i<L;i++){D du=u[i+1]-u[i],w=sqrt(C2(ty,g,v[i],p[i]))*v[i]*sqrt(1+(p[i]>0?q[i]/p[i]:0))+2*fmax(-du,0);D h=(x[i+1]-x[i])/(w+1e-300);if(h<dc)dc=h;}
  D a0=fabs(pf-p[k]-q[k])/(.5*dm[k]),da=sqrt(.2*(x[k+1]-x[k])/(a0+1e-300)),d=fmin(cfl*dc,fmin(cfl*3*da,fmin(1.1*dt,.005*t)));if(t+d>to[io])d=fmax(to[io]-t,1e-15*t);dt=d;D dh=.5*(dt+dto);dto=dt;
  u[k]+=dh*(pf-p[k]-q[k])/(.5*dm[k]);for(i=k+1;i<L;i++)u[i]-=dh*(p[i]+q[i]-p[i-1]-q[i-1])/(.5*(dm[i]+dm[i-1]));for(i=k;i<=L&&i<=N;i++)x[i]+=dt*u[i];
  for(i=k;i<L;i++){D vn=(x[i+1]-x[i])/dm[i],dv=vn-v[i],du=u[i+1]-u[i],qo=q[i];q[i]=du<0?(qq*du*du-ql*sqrt(C2(ty,g,v[i],p[i]))*v[i]*du)*2/(v[i]+vn):0;D qa=.5*(qo+q[i]),en=e[i]-(p[i]+qa)*dv;for(int it=0;it<3;it++)en=e[i]-(.5*(p[i]+P(ty,g,vn,en))+qa)*dv;e[i]=en;v[i]=vn;p[i]=P(ty,g,vn,en);if(p[i]<0)p[i]=0;}
  t+=dt;if(ns++>200000000||!(u[k]==u[k])){free(b);return 1;}while(top<N-5&&p[top]+q[top]>1e-3*pf)top++;
  while(io<no&&t>=to[io]*(1-1e-13)){D pk=0;int j=top<N-2?top:N-2;for(i=j;i>k;i--){if(p[i]>pk)pk=p[i];else if(p[i]<.99*pk&&pk>.05*pf)break;}int s=j;while(s>k&&p[s]<.5*pk)s--;ms[io]=.5*(M[s]+M[s+1])+(p[s]-.5*pk)/(p[s]-p[s+1]+1e-300)*.5*(M[s+2]-M[s]);
   int a=k;for(int n=0;n<nrec;n++){if(mr[n]<=.5*(M[k]+M[k+1])){D m0=M[k];rec[io*nrec+n]=mr[n]<m0?NAN:pf+(p[k]-pf)*(mr[n]-m0)/(.5*dm[k]);continue;}while(a<N-2&&.5*(M[a+1]+M[a+2])<mr[n])a++;D h=(mr[n]-.5*(M[a]+M[a+1]))/(.5*(M[a+2]-M[a]));rec[io*nrec+n]=p[a]+h*(p[a+1]-p[a]);}io++;}}
 for(i=0;i<N;i++){rhoo[i]=i<k?0:1/v[i];po[i]=i<k?0:p[i];uo[i]=.5*(u[i]+u[i+1]);}free(b);return 0;}
