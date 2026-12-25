import numpy as np,pickle
O=pickle.load(open('info.pkl','rb')); K=32; tk=np.linspace(0,1,K); np.set_printoptions(linewidth=200)
def post(A,sig,prior=.5):
    """posterior sd of ln p at the nodes; prior: random walk of size prior per node + wide level"""
    D=np.diff(np.eye(K),axis=0)/prior; H=D.T@D+np.eye(K)*1e-4
    for a,s in zip(A,sig): H=H+(a/s).T@(a/s)
    return np.sqrt(np.diag(np.linalg.inv(H)))
for n in O:
    Jm,Jr,Jp=O[n]; s=.02; end=Jm[-1:]
    # shock velocity record: D ~ dm/dt ; use differences of ln m at 50 times -> D = m*(dlnm/dt)
    t=np.linspace(.02,1,50); dD=np.gradient(Jm,np.log(t),axis=0); a=(2+n)/2; JD=Jm+dD/a
    r=dict(path=post([JD,end],[s,.01]),density=post([Jr,end],[s,.01]),dens_p=post([Jr,Jp,end],[s,s,.01]),dens_path=post([Jr,JD,end],[s,s,.01]))
    print('n=%g'%n); print('  t      ',np.round(tk[1::3],2))
    for k,v in r.items(): print('  %-10s'%k,np.round(100*v[1::3],1))
    for k,A in(('density',Jr),('density+p',np.r_[Jr,Jp]),('path',JD)): print('   singular values /sigma',k,np.round(np.linalg.svd(A/s)[1][::3],1))
