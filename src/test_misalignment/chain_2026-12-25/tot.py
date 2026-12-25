import sys; sys.path.insert(0,'/home/claude/w'); from chain import *
F=Fcl(.23,3.2)
for lo,hi in ((.3,1),(1,3),(3,60)):
    X=np.geomspace(lo,hi,40); print('closed form vs calculated, x in',lo,hi,{i:np.round(100*np.abs(F(X)-Fsim(i)(X)).max(),1) for i in(1,5,6)}, 'vs runs', end=' ')
    R=pickle.load(open('phi_runs.pkl' if os.path.exists('phi_runs.pkl') else '/home/claude/w/phi_runs.pkl','rb')); print({i:np.round(100*np.abs(F(r['x'])-r['phi'])[(r['x']>=lo)&(r['x']<=hi)],1).tolist() for i,r in R.items() if i!=4})
def lagphi(s,phi,t):
    u=np.linspace(-14,0,3001);S=np.exp(u);ts=s.ts;return b(s)*(1+ts)*(2+ts)*np.trapezoid(phi(t*S)*S**(1+ts)*(1-S),u)
print('total lag: run (diffusion) | one formula phi=0.6(Pi-1)+F | patch part, eq part')
for i,T in ((1,(2.,20.)),(2,(2.,20.)),(3,(2.,)),(5,(2.,49.)),(6,(2.,49.))):
    s=pv.Solution(i)
    P=lambda t:.6*np.array([max(s.Pi(q)-1,0) if s.mf(q)<s.ms(q)*.9 else .6 for q in np.atleast_1d(t)])
    for t in T:
        l2=series_lag(i,'2T',[t])[0]*100;l1=series_lag(i,'chi1000',[t])[0]*100;a=100*lagphi(s,P,t);c=100*lag(s,F,t);print('T%d %g ns run %.1f (1T %.1f, eq %.1f) | %.1f = %.1f + %.1f | rule %.1f'%(i,t,l2,l1,l2-l1,a+c,a,c,100*pv.estimate(s,t)))
