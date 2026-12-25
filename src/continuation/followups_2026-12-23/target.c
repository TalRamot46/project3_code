/* C version of theory_extensions/target_hydro.py (TargetHydro, front="massless", no conduction), with the
   artificial viscosity in the energy equation centred in time (mean of the two half steps, as in rad_hydro_sim); the original used the old
   value only, a first-order error in dt that reaches 1% in m_s for stiff targets at cfl = 0.4.
   1-D planar Lagrangian hydro of an ideal gas at rho0 x^-omega, driven at the moving mass m_f(t) = Mf (t/T)^am by
     p+ = Pf (t/T)^ap [1 + G (t/T)^gam] - C (am m_f/t)^2 V+ ,      C = 1 - R (R = enthalpy response; C = 1: bare jump, 0: none).
   out: x,u,v,p at the end; returns V+ and J = mdot^2 V+/p_f at the end; ms from shock_mass (half of the peak excess compression). */
#include <math.h>
#include <stdlib.h>
#include <string.h>
double TS=1e-6; /* start time / final time */
int target(int N,double rho0,double om,double gamma,double mmax,double T,double Mf,double am,double Pf,double ap,double G,double gam,double C,double eps_on_t,
           double cfl,double qq,double ql,double *x,double *u,double *v,double *p,double *res){
  double *M=malloc((N+1)*8),*e=malloc(N*8),*q=malloc(N*8),*P=malloc(N*8),*xi=malloc((N+1)*8); double dm=mmax/N,r=gamma-1; int i,k;
  for(i=0;i<=N;i++){M[i]=dm*i; xi[i]=x[i]=pow((1-om)*M[i]/rho0,1/(1-om)); u[i]=0;}
  for(i=0;i<N;i++){v[i]=(x[i+1]-x[i])/dm; e[i]=1e6; p[i]=r*e[i]/v[i]; q[i]=0;}
  double t=TS*T,dt=-1; long ns=0; double lt=0; k=0;
  while(t<T*(1-1e-12)){
    double s=t/T,m=Mf*pow(s,am); int kn=(int)rint(m/dm); if(kn>N-2)kn=N-2; if(kn<0)kn=0; if(kn>k)k=kn;
    for(i=k;i<N;i++)P[i]=p[i]+q[i];
    double mdot=am*m/t; double pf0=Pf*pow(s,ap); double pf=pf0*(1+G*pow(s,gam)); if(t>=eps_on_t) pf-=C*mdot*mdot*v[k];
    double dcfl=1e300,dacc=1e300; 
    double aprev=(pf-P[k])/(0.5*dm); double ak=aprev;
    for(i=k;i<N;i++){double dx=x[i+1]-x[i],du=u[i+1]-u[i],c=sqrt(gamma*p[i]*v[i])+fabs(du); double z=dx/(c>1e-30?c:1e-30); if(z<dcfl)dcfl=z; z=dx/(fabs(aprev)>1e-30?fabs(aprev):1e-30); if(z<dacc)dacc=z;
      if(i<N-1) aprev=-(P[i+1]-P[i])/dm; }
    dcfl*=cfl; dacc=cfl*sqrt(dacc); double dfr=0.5*dm/mdot; if(1e-2*t<dfr)dfr=1e-2*t;
    double d=dcfl<dacc?dcfl:dacc; if(dfr<d)d=dfr; if(dt>0&&1.2*dt<d)d=1.2*dt; dt=d; if(T-t<dt)dt=T-t;
    u[k]+=dt*ak; for(i=k+1;i<N;i++)u[i]+=dt*(-(P[i]-P[i-1])/dm); u[N]=0; 
    for(i=0;i<k;i++)u[i]=u[k];
    for(i=k;i<=N;i++)x[i]+=dt*u[i]; for(i=0;i<k;i++)x[i]+=dt*u[k];
    for(i=k;i<N;i++){double vn=(x[i+1]-x[i])/dm,dv=vn-v[i]; double du=u[i+1]-u[i],q0=q[i]; q[i]=du<0?(qq*du*du+ql*sqrt(gamma*p[i]*v[i])*-du)*2/(v[i]+vn):0; double en=(e[i]-0.5*(p[i]+q0+q[i])*dv)/(1+0.5*r*dv/vn); e[i]=en>1e-30?en:1e-30; v[i]=vn; p[i]=r*e[i]/vn;}
    t+=dt; ns++; }
  double m=Mf,mdot=am*m/T; res[0]=v[k]; res[1]=mdot*mdot*v[k]/Pf; res[2]=ns; res[3]=k;
  double mx=-1e300,*ex=q; for(i=k;i<N;i++){ex[i]=(1/v[i])*(xi[i+1]-xi[i])/dm-1; if(ex[i]>mx)mx=ex[i];} double h=.5*mx; int j=N-2; while(j>k&&ex[j]<h)j--; 
  res[4]=dm*(j+.5)+dm*(ex[j]-h)/(ex[j]-ex[j+1]); 
  h=1/(gamma-1); j=N-2; while(j>k&&ex[j]<h)j--; res[5]=dm*(j+.5)+dm*(ex[j]-h)/(ex[j]-ex[j+1]); /* half of the strong-shock compression */
  free(M);free(e);free(q);free(P);free(xi); return 0;}

/* same, with ln m_f and ln p tabulated on a uniform grid of ln t */
int target_tab(int N,double rho0,double om,double gamma,double mmax,double T,int nt,double lt0,double dlt,const double*lm,const double*lp,double C,
           double cfl,double qq,double ql,double *x,double *u,double *v,double *p,double *res){
  double *M=malloc((N+1)*8),*e=malloc(N*8),*q=malloc(N*8),*P=malloc(N*8),*xi=malloc((N+1)*8); double dm=mmax/N,r=gamma-1; int i,k;
  for(i=0;i<=N;i++){M[i]=dm*i; xi[i]=x[i]=pow((1-om)*M[i]/rho0,1/(1-om)); u[i]=0;}
  for(i=0;i<N;i++){v[i]=(x[i+1]-x[i])/dm; e[i]=1e6; p[i]=r*e[i]/v[i]; q[i]=0;}
  double t=TS*T,dt=-1; long ns=0; double lt=0; k=0;
  while(t<T*(1-1e-12)){
    double z=(log(t)-lt0)/dlt; int iz=(int)z; if(iz<0)iz=0; if(iz>nt-2)iz=nt-2; double fz=z-iz,am=(lm[iz+1]-lm[iz])/dlt,m=exp(lm[iz]+fz*(lm[iz+1]-lm[iz])); int kn=(int)rint(m/dm); if(kn>N-2)kn=N-2; if(kn<0)kn=0; if(kn>k)k=kn;
    for(i=k;i<N;i++)P[i]=p[i]+q[i];
    double mdot=am*m/t; double pf=exp(lp[iz]+fz*(lp[iz+1]-lp[iz])); pf-=C*mdot*mdot*v[k];
    double dcfl=1e300,dacc=1e300; 
    double aprev=(pf-P[k])/(0.5*dm); double ak=aprev;
    for(i=k;i<N;i++){double dx=x[i+1]-x[i],du=u[i+1]-u[i],c=sqrt(gamma*p[i]*v[i])+fabs(du); double z=dx/(c>1e-30?c:1e-30); if(z<dcfl)dcfl=z; z=dx/(fabs(aprev)>1e-30?fabs(aprev):1e-30); if(z<dacc)dacc=z;
      if(i<N-1) aprev=-(P[i+1]-P[i])/dm; }
    dcfl*=cfl; dacc=cfl*sqrt(dacc); double dfr=0.5*dm/mdot; if(1e-2*t<dfr)dfr=1e-2*t;
    double d=dcfl<dacc?dcfl:dacc; if(dfr<d)d=dfr; if(dt>0&&1.2*dt<d)d=1.2*dt; dt=d; if(T-t<dt)dt=T-t;
    u[k]+=dt*ak; for(i=k+1;i<N;i++)u[i]+=dt*(-(P[i]-P[i-1])/dm); u[N]=0; 
    for(i=0;i<k;i++)u[i]=u[k];
    for(i=k;i<=N;i++)x[i]+=dt*u[i]; for(i=0;i<k;i++)x[i]+=dt*u[k];
    for(i=k;i<N;i++){double vn=(x[i+1]-x[i])/dm,dv=vn-v[i]; double du=u[i+1]-u[i],q0=q[i]; q[i]=du<0?(qq*du*du+ql*sqrt(gamma*p[i]*v[i])*-du)*2/(v[i]+vn):0; double en=(e[i]-0.5*(p[i]+q0+q[i])*dv)/(1+0.5*r*dv/vn); e[i]=en>1e-30?en:1e-30; v[i]=vn; p[i]=r*e[i]/vn;}
    t+=dt; ns++; }
  res[0]=v[k]; res[1]=0; res[2]=ns; res[3]=k;
  double mx=-1e300,*ex=q; for(i=k;i<N;i++){ex[i]=(1/v[i])*(xi[i+1]-xi[i])/dm-1; if(ex[i]>mx)mx=ex[i];} double h=.5*mx; int j=N-2; while(j>k&&ex[j]<h)j--; 
  res[4]=dm*(j+.5)+dm*(ex[j]-h)/(ex[j]-ex[j+1]); 
  h=1/(gamma-1); j=N-2; while(j>k&&ex[j]<h)j--; res[5]=dm*(j+.5)+dm*(ex[j]-h)/(ex[j]-ex[j+1]); /* half of the strong-shock compression */
  free(M);free(e);free(q);free(P);free(xi); return 0;}
