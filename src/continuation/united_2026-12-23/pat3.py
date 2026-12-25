s=open('/home/claude/w/one/t5.py').read().split("if __name__")[0]; exec(s)
L,p,mf=curves0('Au',False); ts=np.array([.5,1,2,5,10,20,45.])
r=[]
for om,rho in((0.,19.32),(.5,19.32),(-.5,19.32)):
    Q=[target(p,lambda t:1e-1*mf(t),rho,om,1.25,0.,0.,ts,t0=1e-6,msmax=dict([(0.,.4),(.5,3.),(-.5,.09)])[om],dlm=d)[:,1] for d in(.012,.006)]; e=2*Q[1]-Q[0]; print(om,np.array2string(e,separator=','),'expo',np.log(e[3]/e[2])/np.log(2.5),flush=True)
