import sys; sys.path.insert(0,'/home/claude/w'); from chain import *
import warnings; warnings.filterwarnings('ignore')
res={}
print('density error %, run vs full formula (similarity F), closed F, and Eq. 94')
for i,T in ((3,2.),(1,2.),(5,2.),(6,2.),(2,2.),(1,20.),(5,50.),(6,50.)):
    s,m,S,_=sigma_ratio(i,T);rr=100*(S**(-1/s.P['g'])-1);w=(m>1.25*s.mf(T))&(m<.9*s.ms(T));y=np.convolve(np.pad(rr,10,mode='edge'),np.ones(21)/21,'valid');X=m[w]/s.ms(T);Y=y[w]
    z=np.array([.01,.02,.035,.05,.07,.1,.15,.2,.3,.5,.7,.88]);z=z[z>X.min()]
    a=100*dens(s,Fsim(i),z,T);c=100*dens(s,Fcl(.23,3.2),z,T);L=lag(s,Fsim(i),T);l1=series_lag(i,'chi1000',[T*.98])[0];l2=series_lag(i,'2T',[T*.98])[0];lT=1-(1-l2)/(1-l1);e94=100*(-2*s.ts/s.a/s.P['g']*lT*z**(-(1+s.ts)/s.a))
    print('T%d %g ns'%(i,T),z);print('   run    ',np.round(np.interp(z,X,Y),1));print('   full   ',np.round(a,1));print('   closed ',np.round(c,1));print('   Eq 94  ',np.round(e94,1))
    res[(i,T)]=(X,Y)
pickle.dump(res,open('/home/claude/w/dens_runs.pkl','wb'))
print('sensitivity of the one-zone model: lag at t for G x (.7,1,1.3), and start')
for i,T in ((1,2.),(3,2.),(2,2.),(5,2.),(6,2.),(1,20.),(5,50.),(6,50.)):
    s=pv.Solution(i);o=[]
    for f,x0 in ((.7,.005),(1,.005),(1.3,.005),(1,.02)):
        g=run(s,f*s.G(.05),x0=x0);xx=np.geomspace(x0*1.1,390,400);ff=np.array([g(y)[0] for y in xx]);Fz=lambda x:np.interp(np.log(x),np.log(xx),ff);o.append(100*lag(s,Fz,T))
    print(i,T,np.round(o,2))
