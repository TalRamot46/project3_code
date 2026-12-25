import sys; sys.path.insert(0,'/home/claude/w'); from chain import *; import warnings; warnings.filterwarnings('ignore')
F=Fcl(.20,4.); R=pickle.load(open('/home/claude/w/phi_runs.pkl','rb')); N=pickle.load(open('/home/claude/w/dens_runs.pkl','rb'))
for lo,hi in ((.3,1),(1,5),(5,100)): print('F - run, x in',lo,hi,{i:np.round(100*(F(r['x'])-r['phi'])[(r['x']>=lo)&(r['x']<hi)&((r['x']>.9)|(i!=1))],1).tolist() for i,r in R.items() if i!=4})
for i in (1,2,3,5,6):
    s=pv.Solution(i);X,Y=N[(i,2.)];z=np.geomspace(max(X.min(),.012 if i==3 else X.min()),.86,9);d=100*dens(s,F,z,2.);y=np.interp(z,X,Y);print('dens T%d'%i,np.round(z,2),'run',np.round(y,1),'th',np.round(d,1),'ratio',np.round(d/y,2))
def lagphi(s,phi,t):
    u=np.linspace(-14,0,3001);S=np.exp(u);ts=s.ts;return b(s)*(1+ts)*(2+ts)*np.trapezoid(phi(t*S)*S**(1+ts)*(1-S),u)
for i,T in ((1,(2.,20.)),(2,(2.,20.)),(3,(2.,)),(5,(2.,49.)),(6,(2.,49.))):
    s=pv.Solution(i);P=lambda t:.6*np.array([max(s.Pi(q)-1,0) if s.mf(q)<s.ms(q)*.9 else .6 for q in np.atleast_1d(t)])
    for t in T:
        l2=series_lag(i,'2T',[t*.985])[0]*100;a=100*lagphi(s,P,t);c=100*lag(s,F,t);k=(1-l2/100)
        print('T%d %g: total run %.1f formula %.1f | shock position of the solution corrected by (1-l): remaining error %+.2f points'%(i,t,l2,a+c,100*((1-(a+c)/100)/k-1)))
