/* 2T similarity ODEs (twoT_selfsimilar.py), optional lag term of lag.py.  Rosenbrock 4(3) (Shampine/Kaps-Rentrop), numerical Jacobian.
   par: 0 c 1 av 2 au 3 ap 4 r 5 k 6 beta 7 lam 8 alpha 9 lamP 10 alphaP 11 L 12 sg 13 xif 14 Pf */
#include <math.h>
#include <string.h>
#include <stdlib.h>
#define N 5
typedef struct {const double *p; int nr; const double *ru,*rlV,*rU,*rP; int hint;} Ctx;
static void ref(Ctx*c,double y,double*V,double*U,double*P){double u; if(y>1-1e-14)y=1-1e-14; u=y<.5?log(2*y):-log(2*(1-y)); int lo=0,hi=c->nr-1; if(u<=c->ru[0]){hi=1;} else if(u>=c->ru[hi]){lo=hi-1;} else while(hi-lo>1){int m=(lo+hi)/2; if(c->ru[m]<=u)lo=m; else hi=m;} 
  double f=(u-c->ru[lo])/(c->ru[hi]-c->ru[lo]); *V=exp(c->rlV[lo]+f*(c->rlV[hi]-c->rlV[lo])); *U=c->rU[lo]+f*(c->rU[hi]-c->rU[lo]); *P=c->rP[lo]+f*(c->rP[hi]-c->rP[lo]);}
static void rhs(Ctx*C,double s,const double*y,double*d){ /* s = ln xi */
  const double*q=C->p; double xi=exp(s),V=y[0],U=y[1],P=y[2],S=y[3],W=y[4]; if(V<1e-300)V=1e-300; if(P<1e-300)P=1e-300; double cx=q[0]*xi,r=q[4],G=1+r; double lT=(log(P)+q[5]*log(V))/q[6],T=exp(lT),lV=log(V);
  double Q=q[11]*exp(-q[10]*lT-q[9]*lV)*(W-T*T*T*T); double AV=q[1]*V,AU=q[2]*U,AE=(q[1]+q[3])*P*V;
  if(C->nr>0&&q[12]!=0){double V0,U0,P0; ref(C,xi/q[13],&V0,&U0,&P0); AV-=q[12]*(V-V0); AU-=q[12]*(U-U0); AE-=q[12]*(P*V-P0*V0);}
  double Nn=Q-P*AV-(AE-cx*V*(AU+cx*AV))/r,D=cx/r*(G*P-cx*cx*V),Vp=Nn/D,Up=AV+cx*Vp,Pp=-AU-cx*Up,Wp=-4*S/(q[6]*exp(q[7]*lV+q[8]*lT)); d[0]=xi*Vp;d[1]=xi*Up;d[2]=xi*Pp;d[3]=-xi*Q;d[4]=xi*Wp;}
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
static void frhs(Ctx*C,double s,const double*z,double*d){ /* s = ln V; z = (ln(W - Theta^4), xi_f - xi) */
  const double*q=C->p;double V=exp(s),xif=q[13],Pf=q[14],cxf=q[0]*xif,h=(1+1/q[4])*Pf,lT=(log(Pf)+q[5]*s)/q[6],T4=exp(4*lT),g=exp(z[0]);
  double K0T=4*cxf*cxf*h*h/(q[6]*q[11]); d[0]=V*K0T*exp((1-q[7]+q[9])*s+(q[10]-q[8])*lT)/g/g-4*q[5]/q[6]*T4/g; d[1]=-V*cxf*h/(q[11]*exp(-q[10]*lT-q[9]*s)*g);}
int front(const double*par,double V0,double*y0,double*xi0){
  Ctx C={par,0,0,0,0,0,0}; const double*q=par;double xif=q[13],Pf=q[14],cxf=q[0]*xif,h=(1+1/q[4])*Pf;double K0=4*cxf*cxf*h*h/(q[6]*q[11])*pow(Pf,(q[10]-q[8])/q[6]);double e=1-q[7]+q[9]+q[5]*(q[10]-q[8])/q[6],sW=(e+1)/2,w0=sqrt(2*K0/(e+1));
  double s=log(V0)-log(1e6),s1=log(V0);double Tv=exp(4*(log(Pf)+q[5]*s)/q[6]),z[N]={log(fmax(w0*exp(sW*s)-Tv,1e-300)),0},f[N],zn[N],er[N];double Vs=exp(s),ex=-q[5]*q[10]/q[6]-q[9]+sW,Ac=q[11]*pow(Pf,-q[10]/q[6])*w0/(cxf*h);z[1]=-pow(Vs,1-ex)/((1-ex)*Ac);
  if(sW>=4*q[5]/q[6]-1e-9||w0*pow(Vs,sW)<=2*exp(4*(log(Pf)+q[5]*s)/q[6])){ /* no radiative precursor at V -> 0: slaved gap */
    double lT=(log(Pf)+q[5]*s)/q[6],T4=exp(4*lT),gp=4*cxf*cxf*h*h/(q[6]*q[11])*exp((1-q[7]+q[9])*s+(q[10]-q[8])*lT)/(4*q[5]/q[6]*T4/Vs); z[0]=log(gp); z[1]=-Vs*cxf*h/(q[11]*exp(-q[10]*lT-q[9]*s)*gp); }
  double hs=.01;int n=0;
  while(s<s1-1e-13&&n++<100000){if(s+hs>s1)hs=s1-s;frhs(&C,s,z,f);if(step(frhs,&C,2,s,hs,z,f,zn,er)){hs*=.3;continue;}double em=fmax(fabs(er[0])/1e-10,fabs(er[1])/(1e-10*fabs(zn[1])+1e-30));if(em>1){hs*=fmax(.2,.9*pow(em,-1./3));continue;}s+=hs;memcpy(z,zn,16);hs*=fmin(3,.9*pow(em+1e-10,-.25));}
  *xi0=xif-z[1];y0[0]=V0;y0[1]=cxf*V0;y0[2]=Pf-cxf*cxf*V0;y0[3]=-cxf*h*V0;y0[4]=exp(z[0])+exp(4*(log(Pf)+q[5]*log(V0))/q[6]);return n>=100000;}
int shoot(const double*par,int nr,const double*ru,const double*rlV,const double*rU,const double*rP,double V0,double ximin_rel,double rtol,int ng,const double*gy,double*gout,double*yend,double*info){
  Ctx C={par,nr,ru,rlV,rU,rP,0};double y[N],xi0;if(front(par,V0,y,&xi0))return 4;double s=log(xi0),s1=log(par[13]*ximin_rel),f[N],yn[N],er[N],fn[N];double h=-1e-7;int st=0,n=0,ig=0; /* gy descending in y */
  double G=1+par[4]; rhs(&C,s,y,f);
  while(s>s1*(1)+0&&s-s1>1e-12){if(n++>400000){st=3;break;}if(s+h<s1)h=s1-s;if(step(rhs,&C,N,s,h,y,f,yn,er)){h*=.25;if(-h<1e-15){st=3;break;}continue;}
    double em=0;for(int i=0;i<N;i++){double sc=rtol*fmax(fabs(yn[i]),fabs(y[i]))+1e-16;em=fmax(em,fabs(er[i])/sc);}if(em>1||yn[0]<=0){h*=fmax(.1,.9*pow(em,-1./3));if(-h<1e-15){st=3;break;}continue;}
    double sn=s+h,xi=exp(sn);rhs(&C,sn,yn,fn);
    while(ig<ng){double sg=log(gy[ig]*par[13]);if(sg>s){for(int i=0;i<N;i++)gout[ig*N+i]=NAN;ig++;continue;}if(sg<sn)break;double th=(sg-s)/h,a=th*th*(3-2*th),b=th*(1-th)*(1-th),c=-th*th*(1-th);for(int i=0;i<N;i++)gout[ig*N+i]=y[i]+a*(yn[i]-y[i])+h*(b*f[i]+c*fn[i]);ig++;}
    s=sn;memcpy(y,yn,sizeof y);memcpy(f,fn,sizeof f);if(y[2]<=0){st=2;break;}if(par[0]*par[0]*xi*xi*y[0]>=(1-1e-9)*G*y[2]){st=1;break;}h*=fmin(3,.9*pow(em+1e-10,-.25));}
  memcpy(yend,y,sizeof y);info[0]=n;info[1]=exp(s)/par[13];return st;}

/* same integration from a given state (xi0, y0) */
int shoot_from(const double*par,double xi0,const double*y0,int nr,const double*ru,const double*rlV,const double*rU,const double*rP,double ximin_rel,double rtol,int ng,const double*gy,double*gout,double*yend,double*info){
  Ctx C={par,nr,ru,rlV,rU,rP,0};double y[N];memcpy(y,y0,sizeof y);double s=log(xi0),s1=log(par[13]*ximin_rel),f[N],yn[N],er[N],fn[N];double h=-1e-13;int st=0,n=0,ig=0; /* gy descending in y */
  double G=1+par[4]; rhs(&C,s,y,f);
  while(s>s1*(1)+0&&s-s1>1e-12){if(n++>400000){st=3;break;}if(s+h<s1)h=s1-s;if(step(rhs,&C,N,s,h,y,f,yn,er)){h*=.25;if(-h<1e-18){st=3;break;}continue;}
    double em=0;for(int i=0;i<N;i++){double sc=rtol*fmax(fabs(yn[i]),fabs(y[i]))+1e-16;em=fmax(em,fabs(er[i])/sc);}if(em>1||yn[0]<=0){h*=fmax(.1,.9*pow(em,-1./3));if(-h<1e-18){st=3;break;}continue;}
    double sn=s+h,xi=exp(sn);rhs(&C,sn,yn,fn);
    while(ig<ng){double sg=log(gy[ig]*par[13]);if(sg>s){for(int i=0;i<N;i++)gout[ig*N+i]=NAN;ig++;continue;}if(sg<sn)break;double th=(sg-s)/h,a=th*th*(3-2*th),b=th*(1-th)*(1-th),c=-th*th*(1-th);for(int i=0;i<N;i++)gout[ig*N+i]=y[i]+a*(yn[i]-y[i])+h*(b*f[i]+c*fn[i]);ig++;}
    s=sn;memcpy(y,yn,sizeof y);memcpy(f,fn,sizeof f);if(y[2]<=0){st=2;break;}if(par[0]*par[0]*xi*xi*y[0]>=(1-1e-9)*G*y[2]){st=1;break;}h*=fmin(3,.9*pow(em+1e-10,-.25));}
  memcpy(yend,y,sizeof y);info[0]=n;info[1]=exp(s)/par[13];return st;}
