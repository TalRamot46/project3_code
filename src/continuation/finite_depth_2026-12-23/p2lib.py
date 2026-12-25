import numpy as np, os, json
from rth import MAT, expo
U='/home/claude/w/uni/'; C=dict(Au=(8.82,.41146),Cu=(2.95,.39303),Al=(1.96,.42221))
def load(f): return np.load(U+'runs/'+f)['o']
def smooth(t,y,X,w=.13): x=np.log(t); k=np.exp(-.5*(np.subtract.outer(np.log(np.atleast_1d(X)),x)/w)**2)*np.isfinite(y); return (k@np.nan_to_num(y))/k.sum(1)
def dint(t,p):
    c=np.polyfit(np.log(t[:8]),np.log(p[:8]),1)[0]; I=np.zeros(t.size); J=np.zeros(t.size); I[0]=p[0]*t[0]/(1+c); J[0]=I[0]*t[0]/(2+c)
    for i in range(1,t.size): dt=t[i]-t[i-1]; I[i]=I[i-1]+.5*(p[i]+p[i-1])*dt; J[i]=J[i-1]+.5*(I[i]+I[i-1])*dt
    return I,J
def curves(m,bath='',d='0.01'):
    A=load(f'{m}_r100_TR_d{d}_T1_k1{bath}.npz'); B=load(f'{m}_r100_1T_d{d}_T1_k1.npz'); t=A[:,0]; ok=(A[:,3]>0)&(B[:,3]>0); A,B,t=A[ok],B[ok],t[ok]; I,J=dint(t,A[:,3]); I0,J0=dint(t,B[:,3]); L1,q=C[m]; return dict(t=t,L=L1*t**q,phi=1-A[:,3]/B[:,3],lag=1-A[:,2]/B[:,2],front=1-A[:,1]/B[:,1],form=1-np.sqrt(J/J0),t1=L1**(-1/q),I=I,I0=I0,p0=B[:,3],p=A[:,3])
if __name__=='__main__':
    for m in('Au','Cu','Al'):
        for b in('','_milne'):
            if not os.path.exists(U+f'runs/{m}_r100_TR_d0.01_T1_k1{b}.npz'): continue
            c=curves(m,b); G=np.array([1,1.5,2,3,4,5,7,10,13,20,27]); G=G[(G<c['L'][-1]*1.02)]; X=np.interp(np.log(G),np.log(c['L']),np.log(c['t'])); X=np.exp(X); f=lambda k:smooth(c['t'],c[k],X)
            print(m,b or 'marshak','depth',G); 
            for k in('phi','front','lag','form'): print('   %-6s'%k,np.round(f(k),4))
            print('   lag x depth',np.round(f('lag')*G,3))
