/* planar Lagrangian hydro of an ideal gas, rho0 x^-om, cold, driven at the moving mass mb(t) by p(t); both tabulated in ln t. Mesh: equal cells to mu, then growth g. */
#include <math.h>
#include <stdlib.h>
int hy(int N,const double*M,double rho0,double om,double gam,double t0,double T,int nt,double lt0,double dlt,const double*lm,const double*lp,double cfl,double qq,double ql,double*rhoo,double*po,double*uo,double*res){
 double r=gam-1;double*b=calloc(9*(N+2),8),*x=b,*u=x+N+2,*v=u+N+2,*e=v+N+2,*p=e+N+2,*q=p+N+2,*dm=q+N+2,*r0=dm+N+2;int i,k=0;long ns=0;
 for(i=0;i<=N;i++)x[i]=pow((1-om)*M[i]/rho0,1/(1-om));
 for(i=0;i<N;i++){dm[i]=M[i+1]-M[i];v[i]=(x[i+1]-x[i])/dm[i];r0[i]=1/v[i];e[i]=1e6;p[i]=r*e[i]/v[i];}
 double t=t0,dt=1e-3*t0;
 while(t<T*(1-1e-12)){
  double z=(log(t)-lt0)/dlt;int iz=(int)z;if(iz<0)iz=0;if(iz>nt-2)iz=nt-2;double fz=z-iz,m=exp(lm[iz]+fz*(lm[iz+1]-lm[iz])),pf=exp(lp[iz]+fz*(lp[iz+1]-lp[iz]));
  while(k<N-3&&.5*(M[k]+M[k+1])<m)k++;
  double dc=1e300;for(i=k;i<N;i++){double dx=x[i+1]-x[i],du=u[i+1]-u[i],c=sqrt(gam*(p[i]+q[i])*v[i])+2*fmax(-du,0);double h=dx/(c+1e-30);if(h<dc)dc=h;}
  double a0=fabs(pf-p[k]-q[k])/(.5*dm[k]);double da=sqrt(.2*(x[k+1]-x[k])/(a0+1e-30));
  double d=fmin(cfl*dc,fmin(cfl*da*3,fmin(1.1*dt,.005*t)));if(T-t<d)d=T-t;dt=d;
  u[k]+=dt*(pf-p[k]-q[k])/(.5*dm[k]);for(i=k+1;i<N;i++)u[i]-=dt*(p[i]+q[i]-p[i-1]-q[i-1])/(.5*(dm[i]+dm[i-1]));u[N]=0;
  for(i=k;i<=N;i++)x[i]+=dt*u[i];
  for(i=k;i<N;i++){double vn=(x[i+1]-x[i])/dm[i],dv=vn-v[i],du=u[i+1]-u[i],qo=q[i];q[i]=du<0?(qq*du*du-ql*sqrt(gam*p[i]*v[i])*du)*2/(v[i]+vn):0;double en=(e[i]-(.5*p[i]+.5*(qo+q[i]))*dv)/(1+.5*r*dv/vn);e[i]=en>1e-30?en:1e-30;v[i]=vn;p[i]=r*e[i]/vn;}
  t+=dt;ns++;}
 for(i=0;i<N;i++){rhoo[i]=i<k?0:1/v[i];po[i]=i<k?0:p[i];uo[i]=u[i];}
 res[0]=k;res[1]=ns;free(b);return 0;}
