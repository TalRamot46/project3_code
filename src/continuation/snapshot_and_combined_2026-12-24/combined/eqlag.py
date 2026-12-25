"""equilibration part alone: two-temperature family (no simulation) -> pressure deficit and lag, against the runs of the main paper (cold_2T vs cold_chi1000)"""
from sixb import *; import pickle; import sixb as SB; sys.path[:0]=['/home/claude/w/eq']
os.chdir('/home/claude/w/p3/src/test_misalignment/causes_2026-12-24'); import a3; from a3 import hist,I,pv,path
os.chdir('/home/claude/w/thy')
def ode_mode(i,mode,ts,solid=True):
    g0=SB.get; SB.get=lambda m,tau=0.,**k:g0(m,tau,mode=mode); SB.fields.cache_clear(); x,t0=SB.solve(i,True,ts); SB.get=g0; SB.fields.cache_clear(); y,_=SB.solve(i,False,ts); return 1-x/y
if __name__=='__main__':
    out={}
    for i,T in((1,(.05,.1,.2,.5,1.,2.,5.,20.)),(3,(.05,.1,.2,.5,1.,2.)),(5,(.1,.2,.5,1.,2.,5.,20.,50.)),(6,(.2,.5,1.,2.,5.,20.,50.)),(2,(.1,.5,2.,20.))):
        s=pv.Solution(i); T=np.array(T); H={}
        for ph in('chi1000','2T'): t,m,p=hist(i,ph); H[ph]=I(t,p,lambda t:s.psh*np.asarray(t)**s.ts); 
        w=np.exp(np.linspace(-.12,.12,9)); d=np.array([1-np.mean([H['2T'](np.array([x*q]))[0]/H['chi1000'](np.array([x*q]))[0] for q in w]) for x in T]); q=np.array([s.equil(x) for x in T]); m,tau=SB.ML[i]
        lag=pv.lag_series(s,'2T',T)-pv.lag_series(s,'chi1000',T) if i!=2 or True else None
        if i==2: print('T2 runs: t/teq',np.round(q,1),'deficit %',np.round(100*d,1),'lag',np.round(100*lag,2)); continue
        L=SB.get(m,tau,mode='_2T'); D=s.depth(T); th=L['fam'](D/L['depth']); l=ode_mode(i,'_2T',T); out[i]=dict(T=T,q=q,run=d,thy=th,lag=lag,lth=l)
        print('T%d t'%i,T); print('   t/teq  ',np.round(q,1)); print('   deficit: run',np.round(100*d,1),'theory',np.round(100*th,1)); print('   lag: run',np.round(100*lag,2),' theory (one ODE)',np.round(100*l,2),flush=True)
    pickle.dump(out,open('/home/claude/w/cross/eqlag.pkl','wb'))
