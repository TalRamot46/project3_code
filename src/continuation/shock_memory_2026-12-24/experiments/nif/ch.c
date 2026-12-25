// 1D spherical Lagrangian hydro of a CH shell, Mie-Gruneisen on the linear Hugoniot D=c0+S u. Units: um, ns, g/cc -> pressure unit g/cc um^2/ns^2 = 0.01 Mbar (1 GPa=1)
#include <math.h>
#include <stdlib.h>
static inline double pr(double v,double e,double r0,double c0,double S,double G){ double v0=1/r0,x=1-v/v0; double pH,eH; if(x>=0){ double q=1-S*x; if(q<.02)q=.02; pH=r0*c0*c0*x/(q*q); eH=.5*pH*(v0-v);} else {pH=r0*c0*c0*x*exp(4*x); eH=0;} double p=pH+G/v*(e-eH); return p>0?p:0; }
static inline double V3(double a,double b){return (a-b)*(a*a+a*b+b*b)/3;}
// nodes: tn,lp (ln pressure), ablation: mdot=A*p^B . returns arrival time of the shock at each cell edge
int run(int N,double R0,double L,double r0,double c0,double S,double G,int nt,const double*tn,const double*pn,double A,double B,double tmax,double cfl,double*arr,double*mfout){
 double*r=malloc((N+1)*8),*u=calloc(N+1,8),*v=malloc(N*8),*e=calloc(N,8),*p=calloc(N,8),*q=calloc(N,8),*m=malloc(N*8),*qm=calloc(N,8),*tm=calloc(N,8); double L2=L;
 for(int i=0;i<=N;i++){r[i]=R0-L2*i/N; arr[i]=-1;} for(int i=0;i<N;i++){v[i]=1/r0; m[i]=r0*V3(r[i],r[i+1]);}
 double t=tn[0],mf=0; int k=0,ib=0; double mc=0; int st=0; arr[0]=t; long it=0;
 while(t<tmax){ double dt=.02; int i1=ib; int k0=k; while(k0<nt-2&&t>tn[k0+1])k0++; double w0=(t-tn[k0])/(tn[k0+1]-tn[k0]); if(w0>1)w0=1; double pb0=fmax(pn[k0]+w0*(pn[k0+1]-pn[k0]),pn[k0+1]*.05); for(int i=ib;i<N;i++){ if(p[i]>0||q[i]>0||i<ib+3){ double g=3.; double cs=sqrt(4.*(p[i]+q[i]+(i<ib+3?pb0:0)+1e-9)*v[i])+c0*.7; double d=(r[i]-r[i+1])/(cs+2*fabs(u[i]-u[i+1])); if(d*cfl<dt)dt=d*cfl; i1=i;} }
  if(dt<1e-6){st=1;break;} while(k<nt-2&&t>tn[k+1])k++; double w=(t-tn[k])/(tn[k+1]-tn[k]); if(w>1)w=1; double pb=pn[k]+w*(pn[k+1]-pn[k]);
  mf+=dt*A*pow(pb>0?pb:0,B)*R0*R0; while(ib<N-5&&mc+m[ib]<mf){mc+=m[ib];ib++;}
  int hi=i1+4<N?i1+4:N; for(int i=ib;i<=hi&&i<N;i++){ double pl=i==ib?pb:p[i-1]+q[i-1]; double mm=i==ib?.5*m[i]:.5*(m[i-1]+m[i]); u[i]+=dt*r[i]*r[i]*(pl-p[i]-q[i])/mm; }           // u inward positive
  for(int i=ib;i<=hi&&i<N;i++) r[i]-=dt*u[i];
  for(int i=ib;i<hi&&i<N;i++){ double vn=V3(r[i],r[i+1])/m[i]; if(vn<=0){st=2;break;} double du=u[i]-u[i+1]; double qn=0; if(vn<v[i]&&du>0) qn=(2.*du*du+.3*du*sqrt(3*p[i]*vn+c0*c0*.3))/vn; double pp=p[i],en=e[i]; for(int j=0;j<3;j++){ en=e[i]-(.5*(p[i]+pp)+.5*(q[i]+qn))*(vn-v[i]); pp=pr(vn,en,r0,c0,S,G);} if(en<0)en=0; v[i]=vn;e[i]=en;p[i]=pp;q[i]=qn; }
  if(st)break; t+=dt;
  // arrival = time of the largest viscous pressure in the cell, final once it has dropped to half
  for(int i=ib;i<=hi&&i<N;i++) if(arr[i+1]<0){ if(q[i]>qm[i]){ qm[i]=q[i]; tm[i]=t; } else if(qm[i]>.02*p[i]&&q[i]<.5*qm[i]&&p[i]>5.) arr[i+1]=tm[i]; }
  if(arr[N-4]>0)break; if(++it>400000){st=3;break;} }
 *mfout=mf/R0/R0; free(r);free(u);free(v);free(e);free(p);free(q);free(m);free(qm);free(tm); return st; }
