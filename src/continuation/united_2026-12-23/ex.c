#include <math.h>
#include <string.h>
#define NM 12
/* generic Rosenbrock-4 (Shampine) integrator with adaptive step; kind selects the system.
 par: 0 b 1 mu 2 r 3 al 4 lam 5 cm 6 cv 7 cu 8 cp 9 xf 10 f0 11.. extra */
static int NC=0;static double CZ0,CDZ,CV[4000],CU[4000],CP[4000];
void setc(int n,double z0,double dz,const double*a,const double*b,const double*c){NC=n;CZ0=z0;CDZ=dz;if(n){memcpy(CV,a,n*8);memcpy(CU,b,n*8);memcpy(CP,c,n*8);}}
typedef struct{int kind;const double*p;double sonic;} S_;
static int NF=0,HF=0;static double ZF[20000],FF[20000];
void setf(int n,const double*z,const double*f){NF=n;HF=0;memcpy(ZF,z,n*8);memcpy(FF,f,n*8);}
static double fint(double z){if(NF==0)return 1./3;if(z<=ZF[0])return FF[0];if(z>=ZF[NF-1])return FF[NF-1];int lo=0,hi=NF-1;if(HF>=0&&HF<hi&&ZF[HF]<=z&&z<ZF[HF+1]){lo=HF;hi=lo+1;}while(hi-lo>1){int m=(lo+hi)/2;if(ZF[m]<=z)lo=m;else hi=m;}HF=lo;return FF[lo]+(z-ZF[lo])/(ZF[hi]-ZF[lo])*(FF[hi]-FF[lo]);}
static double E1(double x){ if(x<1e-300)return 700; if(x<1.){double s=-.57721566490153286-log(x),t=1;for(int k=1;k<30;k++){t*=-x/k;s-=t/k;}return s;} double b=x+1,c=1e300,d=1/b,h=d;for(int i=1;i<200;i++){double a=-i*(double)i;b+=2;d=1/(a*d+b);c=b+a/c;double de=c*d;h*=de;if(fabs(de-1)<1e-16)break;}return h*exp(-x);}
double e1_(double x){return E1(x);}
static void rhs(S_*S,double z,const double*y,double*d){const double*p=S->p;double b=p[0],mu=p[1],r=p[2],al=p[3],lam=p[4],cm=p[5],cv=p[6],cu=p[7],cp=p[8],xf=p[9],f0=p[10];
 double V=exp(y[1]),U=y[2],P=y[3]>1e-300?y[3]:1e-300,lth=(log(P)+(1-mu)*y[1]-log(r))/b,K=exp(-al*lth-lam*y[1]);
 if(S->kind==2){ /* full transport (VEF); z = optical depth counted from the foot; y0=ln(1-x/xf); y4=Sigma; y5=f*W ; par10 = That */
   if(NC){double w=(y[0]-CZ0)/CDZ;int i=0;if(!(w>0))w=0;else if(w>=NC-1){i=NC-2;w=1;}else{i=(int)w;w-=i;}cv=CV[i]+w*(CV[i+1]-CV[i]);cu=CU[i]+w*(CU[i+1]-CU[i]);cp=CP[i]+w*(CP[i+1]-CP[i]);}
   double q=exp(y[0]),x=xf*(1-q),T4=exp(4*lth),W=y[5]/fint(y[0]),Q=K*f0*f0*(W-T4),A=(r*Q-cp*P*V-cm*cu*x*U*V)/((1+r)*P-cm*cm*x*x*V),dV=(cv*V-A)/(cm*x),dP=-cu*U+cm*x*A;
   S->sonic=((1+r)*P-cm*cm*x*x*V)/P; d[0]=1/(K*xf*q);d[1]=-dV/V/K;d[2]=-A/K;d[3]=-dP/K;d[4]=Q/K;d[5]=y[4];}
 else if(S->kind==3||S->kind==4){ double x=y[0]; lth=(log(P)+(1-mu)*y[1]-log(r*p[9]))/b; 
   if(S->kind==4){ /* adiabatic slab: z=ln x ; y0 dummy */ x=exp(z); double A=(-cp*P*V-cm*cu*x*U*V)/((1+r)*P-cm*cm*x*x*V),dV=(cv*V-A)/(cm*x); S->sonic=((1+r)*P-cm*cm*x*x*V)/P; d[0]=x;d[1]=x*dV/V;d[2]=x*A;d[3]=x*(-cu*U+cm*x*A);}
   else { K=p[10]*exp(-al*lth-lam*y[1]-p[11]*log(x>1e-300?x:1e-300)); double T4=exp(4*lth),W=y[5]/fint(log(x/p[13])),Q=p[12]*K*(W-T4),A=(r*Q-cp*P*V-cm*cu*x*U*V)/((1+r)*P-cm*cm*x*x*V),dV=(cv*V-A)/(cm*x),dP=-cu*U+cm*x*A;
   S->sonic=((1+r)*P-cm*cm*x*x*V)/P; d[0]=-1/K;d[1]=-dV/V/K;d[2]=-A/K;d[3]=-dP/K;d[4]=Q/K;d[5]=y[4]/p[12];}}
 else if(S->kind==0){ /* z=tau, y0=x */
   double x=y[0],E=exp(-z),E2=z>1e-14?E-z*E1(z):1,Q=K*2*f0*E2,A=(r*Q-cp*P*V-cm*cu*x*U*V)/((1+r)*P-cm*cm*x*x*V),dV=(cv*V-A)/(cm*x),dP=-cu*U+cm*x*A;
   S->sonic=((1+r)*P-cm*cm*x*x*V)/P; d[0]=1/K;d[1]=dV/V/K;d[2]=A/K;d[3]=dP/K;}
 else { /* kind 1: diffusion; z=ln(1-x/xf); y0 = theta^4 (redundant, for output) ; y4=Sigma ; y5 = optical depth from the front */
   double q=exp(z),x=xf*(1-q),Z=y[4],T4=exp(4*lth),g=-.75*K*Z/T4,den=(1-mu)*P/V-cm*cm*x*x,dV=(b*g*P+cu*U-cm*cv*x*V)/den,A=cv*V-cm*x*dV,dP=-cu*U+cm*x*A,Q=((cp+cv)*P*V-cm*x*(dP*V+P*dV))/r+P*A,J=-xf*q;
   S->sonic=den*V/P; d[0]=J*(-3*K*Z);d[1]=J*dV/V;d[2]=J*A;d[3]=J*dP;d[4]=-J*Q;d[5]=-J*K;}
}
static int lu(double a[NM][NM],int*ip,int n){for(int i=0;i<n;i++)ip[i]=i;for(int k=0;k<n;k++){int m=k;for(int i=k+1;i<n;i++)if(fabs(a[i][k])>fabs(a[m][k]))m=i;if(a[m][k]==0||a[m][k]!=a[m][k])return 1;if(m!=k){for(int j=0;j<n;j++){double t=a[m][j];a[m][j]=a[k][j];a[k][j]=t;}int t=ip[m];ip[m]=ip[k];ip[k]=t;}for(int i=k+1;i<n;i++){a[i][k]/=a[k][k];for(int j=k+1;j<n;j++)a[i][j]-=a[i][k]*a[k][j];}}return 0;}
static void sol(double a[NM][NM],int*ip,double*b,int n){double x[NM];for(int i=0;i<n;i++){x[i]=b[ip[i]];for(int j=0;j<i;j++)x[i]-=a[i][j]*x[j];}for(int i=n-1;i>=0;i--){for(int j=i+1;j<n;j++)x[i]-=a[i][j]*x[j];x[i]/=a[i][i];}memcpy(b,x,n*8);}
static int step(S_*C,int n,double s,double h,const double*y,const double*fy,double*yn,double*err){
  double J[NM][NM],dfs[NM],a[NM][NM],yt[NM],ft[NM],g1[NM],g2[NM],g3[NM],g4[NM];int ip[NM];
  for(int j=0;j<n;j++){memcpy(yt,y,n*8);double e=1e-7*fabs(y[j]);if(e<1e-12)e=1e-12;yt[j]+=e;e=yt[j]-y[j];rhs(C,s,yt,ft);for(int i=0;i<n;i++)J[i][j]=(ft[i]-fy[i])/e;}
  {double e=1e-7*(fabs(s)>1?fabs(s):1)*(h>0?1:-1);if(C->kind==0&&fabs(e)>.01*fabs(h))e=.01*h;rhs(C,s+e,y,ft);for(int i=0;i<n;i++)dfs[i]=(ft[i]-fy[i])/e;}
  for(int i=0;i<n;i++){for(int j=0;j<n;j++)a[i][j]=-J[i][j];a[i][i]+=1/(.5*h);}if(lu(a,ip,n))return 1;
  for(int i=0;i<n;i++)g1[i]=fy[i]+h*.5*dfs[i];sol(a,ip,g1,n);for(int i=0;i<n;i++)yt[i]=y[i]+2*g1[i];rhs(C,s+h,yt,ft);
  for(int i=0;i<n;i++)g2[i]=ft[i]-1.5*h*dfs[i]-8*g1[i]/h;sol(a,ip,g2,n);for(int i=0;i<n;i++)yt[i]=y[i]+48./25*g1[i]+6./25*g2[i];rhs(C,s+.6*h,yt,ft);
  for(int i=0;i<n;i++)g3[i]=ft[i]+h*121./50*dfs[i]+(372./25*g1[i]+12./5*g2[i])/h;sol(a,ip,g3,n);
  for(int i=0;i<n;i++)g4[i]=ft[i]+h*29./250*dfs[i]+(-112./125*g1[i]-54./125*g2[i]-2./5*g3[i])/h;sol(a,ip,g4,n);
  for(int i=0;i<n;i++){yn[i]=y[i]+19./9*g1[i]+.5*g2[i]+25./108*g3[i]+125./108*g4[i];err[i]=17./54*g1[i]+7./36*g2[i]+125./108*g4[i];if(!(yn[i]==yn[i]))return 1;}return 0;}
/* returns 0 reached z1 ; 1 sonic ; 2 P<=0 ; 4 x reached xe (kind 0) ; 3 failure */
int go(int kind,int n,const double*p,double z0,const double*y0,double z1,double xe,double rtol,double h0,int nmax,double*out,double*info){
 S_ C={kind,p,1};double y[NM],f[NM],yn[NM],er[NM],fn[NM];memcpy(y,y0,n*8);double s=z0,dir=z1>z0?1:-1,h=dir*h0;int st=0,k=0;long it=0;rhs(&C,s,y,f);
 if(out){out[0]=s;memcpy(out+1,y,n*8);k=1;}
 while((z1-s)*dir>1e-14){if(it++>2000000){st=3;break;}if((s+h-z1)*dir>0)h=z1-s;
  if(step(&C,n,s,h,y,f,yn,er)){h*=.25;if(fabs(h)<1e-16){st=3;break;}continue;}
  double em=0;for(int i=0;i<n;i++){double sc=(i==1?rtol:rtol*fmax(fabs(yn[i]),fabs(y[i]))+(i==2||(i==5&&kind==1)?rtol:1e-30));double q=fabs(er[i])/sc;if(kind==1&&i==0)q=0;if(q>em)em=q;}
  int bad=yn[3]<=0; if(em>1||bad){h*=bad?.3:fmax(.1,.9*pow(em,-1./3));if(fabs(h)<1e-15*(1+fabs(s))){st=bad?2:3;break;}continue;}
  rhs(&C,s+h,yn,fn);if(C.sonic<=1e-7){h*=.3;if(fabs(h)<1e-13*(1+fabs(s))){st=1;break;}continue;}
  s+=h;memcpy(y,yn,n*8);memcpy(f,fn,n*8);if(out&&k<nmax){out[(n+1)*k]=s;memcpy(out+(n+1)*k+1,y,n*8);k++;}
  if((kind==0||kind==3)&&y[0]<=xe){st=4;break;} if(kind==2&&y[0]>=xe){st=4;break;}
  h*=fmin(2.5,.9*pow(em+1e-10,-.25));}
 info[0]=it;info[1]=k;info[2]=s;memcpy(info+3,y,n*8);return st;}
