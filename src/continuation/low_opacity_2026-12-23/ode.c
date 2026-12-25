#include <math.h>
#include <string.h>
#include <stdlib.h>
#define N 5
#define AR (1.3718e10*1e-18)
#define CC 29.9792458
typedef struct {const double *p; int nf; const double *zf,*ff; int hint;} Ctx;
/* p: 0 f 1 b 2 mu 3 r 4 k0*mref 5 al 6 lam ; y = V,U,P,F,W=fE ; s = ln xi */
static double fint(Ctx*c,double z){int lo=0,hi=c->nf-1;if(z<=c->zf[0])return c->ff[0];if(z>=c->zf[hi])return c->ff[hi];int h=c->hint;if(h>=0&&h<hi&&c->zf[h]<=z&&z<c->zf[h+1]){lo=h;hi=h+1;}while(hi-lo>1){int m=(lo+hi)/2;if(c->zf[m]<=z)lo=m;else hi=m;}c->hint=lo;return c->ff[lo]+(z-c->zf[lo])/(c->zf[hi]-c->zf[lo])*(c->ff[hi]-c->ff[lo]);}
static void rhs(Ctx*C,double z,const double*y,double*d){const double*q=C->p;double xi=exp(z),V=y[0],P=y[2];if(V<1e-300)V=1e-300;if(P<1e-300)P=1e-300;double lV=log(V),lT=(log(P)+(1-q[2])*lV-log(q[3]*q[0]))/q[1],T4=exp(4*lT),K=q[4]*exp(-q[5]*lT-q[6]*lV),E=y[4]/fint(C,z);
 double xQ=CC*K*(E-AR*T4),xVp=-q[3]*xQ/(xi*((1+q[3])*P-xi*xi*V))*1.0; d[0]=xVp;d[1]=-xi*xVp;d[2]=-xi*xi*xVp;d[3]=-xQ;d[4]=-K*y[3]/CC;}
static int lu(double a[N][N],int*ip,int n){for(int i=0;i<n;i++)ip[i]=i; for(int k=0;k<n;k++){int m=k;for(int i=k+1;i<n;i++)if(fabs(a[i][k])>fabs(a[m][k]))m=i; if(a[m][k]==0)return 1; if(m!=k){for(int j=0;j<n;j++){double t=a[m][j];a[m][j]=a[k][j];a[k][j]=t;}int t=ip[m];ip[m]=ip[k];ip[k]=t;} for(int i=k+1;i<n;i++){a[i][k]/=a[k][k];for(int j=k+1;j<n;j++)a[i][j]-=a[i][k]*a[k][j];}}return 0;}
static void sol(double a[N][N],int*ip,double*b,int n){double x[N];for(int i=0;i<n;i++){x[i]=b[ip[i]];for(int j=0;j<i;j++)x[i]-=a[i][j]*x[j];}for(int i=n-1;i>=0;i--){for(int j=i+1;j<n;j++)x[i]-=a[i][j]*x[j];x[i]/=a[i][i];}memcpy(b,x,n*8);}
typedef void(*F)(Ctx*,double,const double*,double*);
static int step(F f,Ctx*C,int n,double s,double h,const double*y,const double*fy,double*yn,double*err){
  double J[N][N],dfs[N],a[N][N],yt[N],ft[N],g1[N],g2[N],g3[N],g4[N];int ip[N];
  for(int j=0;j<n;j++){memcpy(yt,y,n*8);double e=1e-7*fabs(y[j]);if(e<1e-18)e=1e-18;yt[j]+=e;e=yt[j]-y[j];f(C,s,yt,ft);for(int i=0;i<n;i++)J[i][j]=(ft[i]-fy[i])/e;}
  {double e=1e-7*(fabs(s)>1?fabs(s):1)*(h>0?1:-1);f(C,s+e,y,ft);for(int i=0;i<n;i++)dfs[i]=(ft[i]-fy[i])/e;}
  for(int i=0;i<n;i++){for(int j=0;j<n;j++)a[i][j]=-J[i][j];a[i][i]+=1/(.5*h);} if(lu(a,ip,n))return 1;
  for(int i=0;i<n;i++)g1[i]=fy[i]+h*.5*dfs[i];sol(a,ip,g1,n);for(int i=0;i<n;i++)yt[i]=y[i]+2*g1[i];f(C,s+h,yt,ft);
  for(int i=0;i<n;i++)g2[i]=ft[i]-1.5*h*dfs[i]-8*g1[i]/h;sol(a,ip,g2,n);for(int i=0;i<n;i++)yt[i]=y[i]+48./25*g1[i]+6./25*g2[i];f(C,s+.6*h,yt,ft);
  for(int i=0;i<n;i++)g3[i]=ft[i]+h*121./50*dfs[i]+(372./25*g1[i]+12./5*g2[i])/h;sol(a,ip,g3,n);
  for(int i=0;i<n;i++)g4[i]=ft[i]+h*29./250*dfs[i]+(-112./125*g1[i]-54./125*g2[i]-2./5*g3[i])/h;sol(a,ip,g4,n);
  for(int i=0;i<n;i++){yn[i]=y[i]+19./9*g1[i]+.5*g2[i]+25./108*g3[i]+125./108*g4[i];err[i]=17./54*g1[i]+7./36*g2[i]+125./108*g4[i];if(!(yn[i]==yn[i]))return 1;}return 0;}

/* xi V' = -r Q/((1+r)P - xi^2 V), Q = c kap (E-aT^4) = xQ/xi */
int shoot(const double*q,int nf,const double*zf,const double*ff,double xf,double V0,double U0,double P0,double dv,double xm,double rtol,int nmax,double*out,double*info){
 Ctx C={q,nf,zf,ff,-1};double r=q[3],y[N],f[N],yn[N],er[N],fn[N];double f0=fint(&C,log(xf));
 #define TT4(V) (AR*exp(4*((log(P0+xf*xf*(V0-(V)))+(1-q[2])*log(V)-log(r*q[0]))/q[1])))
 #define HH(V) (xf*((1+1/r)*((P0+xf*xf*(V0-(V)))*(V)-P0*V0)+.5*xf*xf*((V)*(V)-V0*V0)))
 double V=V0*(1+dv),Vm=V0*(1-dv),F=HH(V),B=(TT4(V)-TT4(Vm))/(F-HH(Vm)),A=.5*(-B+sqrt(B*B+4/(f0*CC*CC)));y[0]=V;y[1]=U0+xf*(V0-V);y[2]=P0+xf*xf*(V0-V);y[3]=F;y[4]=f0*(TT4(V)+A*F);
 double s=log(xf),s1=log(xf*xm),h=-1e-13;int st=0,n=0,k=0;rhs(&C,s,y,f);if(out){out[0]=s;memcpy(out+1,y,sizeof y);k=1;}
 while(s-s1>1e-12){if(n++>400000){st=3;break;}if(s+h<s1)h=s1-s;if(step(rhs,&C,N,s,h,y,f,yn,er)){h*=.25;if(-h<1e-18){st=3;break;}continue;}
  double em=0;for(int i=0;i<N;i++){double sc=rtol*fmax(fabs(yn[i]),fabs(y[i]))+1e-30;if(i==1)continue;em=fmax(em,fabs(er[i])/sc);}if(em>1||yn[0]<=0){h*=fmax(.1,.9*pow(em,-1./3));if(-h<1e-18){st=3;break;}continue;}
  double sn=s+h,xi=exp(sn);rhs(&C,sn,yn,fn);s=sn;memcpy(y,yn,sizeof y);memcpy(f,fn,sizeof f);if(out&&k<nmax){out[6*k]=s;memcpy(out+6*k+1,y,sizeof y);k++;}
  if(y[2]<=0){st=2;break;}if(xi*xi*y[0]>=(1-1e-9)*(1+r)*y[2]){st=1;break;}h*=fmin(3,.9*pow(em+1e-10,-.25));}
 info[0]=n;info[1]=k;info[2]=s;memcpy(info+3,y,sizeof y);return st;}

int shoot_from(const double*q,int nf,const double*zf,const double*ff,double z0,const double*y0,double z1,double rtol,int nmax,double*out,double*info){
 Ctx C={q,nf,zf,ff,-1};double r=q[3],y[N],f[N],yn[N],er[N],fn[N];memcpy(y,y0,sizeof y);
 double s=z0,s1=z1,h=-1e-6;int st=0,n=0,k=0;rhs(&C,s,y,f);if(out){out[0]=s;memcpy(out+1,y,sizeof y);k=1;}
 while(s-s1>1e-12){if(n++>400000){st=3;break;}if(s+h<s1)h=s1-s;if(step(rhs,&C,N,s,h,y,f,yn,er)){h*=.25;if(-h<1e-18){st=3;break;}continue;}
  double em=0;for(int i=0;i<N;i++){double sc=rtol*fmax(fabs(yn[i]),fabs(y[i]))+1e-30;if(i==1)continue;em=fmax(em,fabs(er[i])/sc);}if(em>1||yn[0]<=0){h*=fmax(.1,.9*pow(em,-1./3));if(-h<1e-18){st=3;break;}continue;}
  double sn=s+h,xi=exp(sn);rhs(&C,sn,yn,fn);s=sn;memcpy(y,yn,sizeof y);memcpy(f,fn,sizeof f);if(out&&k<nmax){out[6*k]=s;memcpy(out+6*k+1,y,sizeof y);k++;}
  if(y[2]<=0){st=2;break;}if(xi*xi*y[0]>=(1-1e-9)*(1+r)*y[2]){st=1;break;}h*=fmin(3,.9*pow(em+1e-10,-.25));}
 info[0]=n;info[1]=k;info[2]=s;memcpy(info+3,y,sizeof y);return st;}
