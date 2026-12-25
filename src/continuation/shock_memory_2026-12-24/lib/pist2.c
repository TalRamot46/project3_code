/* Lagrangian slab driven by p(t)=t^c (1-w phi(t)), rho0=1, gamma-law; log mass mesh ahead, small cells far behind the shock are merged so that the time step grows with the shocked mass. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
typedef double D;
static D tab(int n,const D*lt,const D*p,D x){D z=(x-lt[0])/(lt[n-1]-lt[0])*(n-1);if(z<=0)return p[0];if(z>=n-1)return p[n-1];int i=(int)z;z-=i;return p[i]+z*(p[i+1]-p[i]);}
int run(int N,const D*mn,D g,int nt,const D*lt,const D*lp,D t0,D res,int no,const D*to,D*out){
 D*a=calloc(12*(N+2),8),*dm=a,*v=a+N+2,*e=v+N+2,*p=e+N+2,*q=p+N+2,*x=q+N+2,*u=x+N+2,*mb=u+N+2;
 for(int i=0;i<N;i++){dm[i]=mn[i+1]-mn[i];v[i]=1;p[i]=1e-12;e[i]=p[i]/(g-1);}for(int j=0;j<=N;j++){x[j]=mn[j];mb[j]=mn[j];}
 D t=t0,dt=1e-3*t0,dto=dt,ml=0;int io=0,top=10;long st=0;
 while(io<no){D dtc=1e99;int M=top+25<N?top+25:N;for(int i=0;i<M;i++){D pm=p[i]+q[i];if(i&&p[i-1]+q[i-1]>pm)pm=p[i-1]+q[i-1];D cs=sqrt(g*pm*v[i]),du=u[i+1]-u[i],h=dm[i]*v[i]/(cs+2*fmax(-du,0)+1e-300);if(h<dtc)dtc=h;}
  D dn=fmin(.4*dtc,fmin(1.05*dt,.005*t));if(t+dn>to[io])dn=fmax(to[io]-t,1e-14*t);dt=dn;D dh=.5*(dt+dto),pd=exp(tab(nt,lt,lp,log(t)));
  u[0]-=dh*(p[0]+q[0]-pd)/(.5*dm[0]);for(int j=1;j<M;j++)u[j]-=dh*(p[j]+q[j]-p[j-1]-q[j-1])/(.5*(dm[j]+dm[j-1]));
  for(int j=0;j<=M;j++)x[j]+=dt*u[j];t+=dt;
  for(int i=0;i<M;i++){D vo=v[i];v[i]=(x[i+1]-x[i])/dm[i];D du=u[i+1]-u[i],qn=0;if(du<0){D cs=sqrt(g*p[i]*vo);qn=2/(v[i]+vo)*(1.5*du*du-.1*cs*du);}q[i]=qn;D dv=v[i]-vo;e[i]=(e[i]-(.5*p[i]+qn)*dv)/(1+.5*(g-1)*dv/v[i]);p[i]=(g-1)*e[i]/v[i];}
  dto=dt;st++;if(!(u[0]==u[0])){free(a);return 1;}
  {int i=M-1;while(i>0&&p[i]<1e-3*pd)i--;top=i;}
  if(st%20==0){D ms=mb[top];if(ms>1.1*ml){ml=ms;int n=0,i=0; /* merge */
     static D W[8][200000];int k=0;D U0=u[0];W[6][0]=U0;W[7][0]=mb[0];W[5][0]=x[0];
     while(i<N){if(i+1<N&&mb[i+2]<.35*ms&&dm[i]+dm[i+1]<res*ms){D m=dm[i]+dm[i+1],uj=u[i+1],mj=.5*m;D ul=u[i],ur=u[i+2];D wl=dm[i+1]/m,wr=dm[i]/m,ui=wl*ul+wr*ur;(void)mj;D ke=.25*m*0;ke=.5*.5*m*(uj-ui)*(uj-ui)*0;W[0][k]=m;W[1][k]=(v[i]*dm[i]+v[i+1]*dm[i+1])/m;W[2][k]=(e[i]*dm[i]+e[i+1]*dm[i+1]+ke)/m;W[4][k]=(q[i]*dm[i]+q[i+1]*dm[i+1])/m;k++;W[6][k]=u[i+2];W[7][k]=mb[i+2];W[5][k]=x[i+2];i+=2;}
       else{W[0][k]=dm[i];W[1][k]=v[i];W[2][k]=e[i];W[4][k]=q[i];k++;W[6][k]=u[i+1];W[7][k]=mb[i+1];W[5][k]=x[i+1];i++;}}
     n=k;if(n<N){top-=N-n;for(int j=0;j<n;j++){dm[j]=W[0][j];v[j]=W[1][j];e[j]=W[2][j];q[j]=W[4][j];p[j]=(g-1)*e[j]/v[j];}for(int j=0;j<=n;j++){u[j]=W[6][j];mb[j]=W[7][j];x[j]=W[5][j];}N=n;if(top<5)top=5;}}}
  while(io<no&&t>=to[io]*(1-1e-12)){int i=N-1;while(i>0&&u[i]<1e-9)i--;D pk=0;for(int j=i;j>=0;j--){if(p[j]>pk)pk=p[j];else if(p[j]<.98*pk)break;}int s=i;while(s>0&&p[s]<.5*pk)s--;D c0=.5*(mb[s]+mb[s+1]),c1=.5*(mb[s+1]+mb[s+2]);out[4*io]=t;out[4*io+1]=c0*pow(c1/c0,(p[s]-.5*pk)/(p[s]-p[s+1]));out[4*io+2]=pk;out[4*io+3]=N;io++;}
 }free(a);return 0;}
