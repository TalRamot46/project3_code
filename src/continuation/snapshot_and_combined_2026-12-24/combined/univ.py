"""phi (deficit of the ablation pressure) against t/t_eq(y=0.05): family (transport, two-temperature diffusion) and simulations of dense walls, five materials"""
import os,sys; H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=['/home/claude/w/thy','/home/claude/w/uni','/home/claude/w/fd/scripts','/home/claude/w/p3/src',H]; os.chdir('/home/claude/w/thy')
from p2theory import *; from p2lib import smooth,load
def K_(m,tau=0.,y=.05):
    L=get(m,tau); M=L['M']; o=L['eo']; x=1-np.exp(o[:,0]); i=np.argsort(x); x=x[i]; V=np.exp(np.interp(y,x,o[i,2])); P=np.interp(y,x,o[i,4]); T=Tf(M,P,V); return 1/(M['b']/4*T**(M['al']+M['b']-4)*V**(M['lam']+M['mu']))/L['depth']**2
if __name__=='__main__':
    X=np.array([.1,.2,.4,1,2.5,5,7,10,20,50,100,200]); print('t/teq  ',X); Q={}
    for m,tau,mode in(('Au',0.,'_2T'),('Cu',0.,'_2T'),('Al',0.,'_2T'),('Au',0.,''),('Cu',0.,''),('Al',0.,''),('Be',0.,''),('Pb',0.,''),('Au',.122957,''),('Cu',.1,''),('Cu',-.1,'')):
        L=get(m,tau,mode=mode); K=K_(m,tau); T=np.sqrt(X/K); print('%-3s tau %.2f %-3s K %.2f depth(t/teq=7) %.2f | deficit %%'%(m,tau,mode or 'TR',K,np.sqrt(7/K)),np.round(100*L['fam'](T/L['depth']),1),'| lag %',np.round(100*pist(L,L['fam'],T),2)[3:])
