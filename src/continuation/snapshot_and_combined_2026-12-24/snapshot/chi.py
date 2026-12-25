from snapinv import MG; import numpy as np
def chi(E,p1):
    D=np.linspace(E.c0*1.02,400,400000); p=E.hug(D,D)[0]; d=np.interp(p1,p,D); a,b=E.hug(d,d*.999),E.hug(d,d*1.001); h=np.log(b[2]/a[2])/np.log(b[0]/a[0]); P,u,r=E.hug(d,d); lab=E.label(0,r,P); gs=E.C(lab,P)**2/(r*P); return d,r/E.rho0,h,gs,h*gs
for n,a in(('Al',(5.35,1.34,2.0,2.70)),('CH',(2.71,1.305,.6,1.05)),('CH high G',(2.71,1.305,1.0,1.05)),('Cu',(3.94,1.489,2.0,8.93))):
    E=MG(*a); print(n,'p[Mbar], D, compression, dlnrho/dlnp Hugoniot, gamma_s, chi, amplification 1/(1-chi)')
    for p in(1,3,5,10,20,50,100): d,c,h,g,x=chi(E,p*100.); print('  %4d %6.1f %.2f  %.3f  %.2f  %.2f  %.1f'%(p,d,c,h,float(g),float(x),1/(1-float(x))))
