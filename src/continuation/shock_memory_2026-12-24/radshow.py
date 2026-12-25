from radinv import *
R=pickle.load(open('pulses_Al.pkl','rb')); ch=Chain('Al',True); to,o=R['Al','peak']; a,T,p,mf,ps,tt=chainT(o[:,0],o[:,2],ch)
for q in(.1,.2,.3,.5,.75,1,1.25,1.5,1.75,2,2.25,2.5,2.7): print('t %.2f T drive %.3f  recovered %.3f | shock pressure at t [Mbar] %.2f, drive %.2f'%(q,PULSE['peak'](q),np.interp(q,a,T),np.interp(q,tt,ps)*1e6,np.interp(q,a,p)*1e6))
