from radinv import *
R=pickle.load(open('/home/claude/w/port/pulses_Al.pkl','rb')); ch=Chain('Al',True); Q={}
for n in('peak','ramp'):
    to,o=R['Al',n]; a,T,p,mf,ps,tt=chainT(o[:,0],o[:,2],ch); x=np.linspace(0,4,1000); Q[n]=dict(true=(x,PULSE[n](x)),rec=(a,T)); w=a>.3; e=T[w]/PULSE[n](a[w])-1; print(n,'rms %.3f max %.3f until %.2f'%(np.sqrt(np.mean(e**2)),abs(e).max(),a.max()))
pickle.dump(Q,open('/home/claude/w/mem/path.pkl','wb'))
