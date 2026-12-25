from p2lib import *; import glob
import sys; sys.path.insert(0,'/home/claude/w/fd/scripts')
def lagf(cp,eta,G,a=.25,b=1.64):
    x=np.geomspace(1e-12,1,6000); lx=np.log(x); y0=x**(1+cp)*(1-x); return np.array([1-np.sqrt(1-np.trapezoid(y0*a/(1+(g*x**eta/b)**2),lx)/np.trapezoid(y0,lx)) for g in np.atleast_1d(G)])
for f in sorted(glob.glob(U+'runs/tau_*.npz')):
    d=np.load(f); r=d['1T']; t=r[:,0]; m=os.path.basename(f).split('_')[1]; s={'Au':1.089,'Cu':1.080,'Al':1.044}[m]; cp,eta=float(d['cp']),float(d['eL']); Lc=float(d['L1sim'])*s; G=np.array([2,3,4,5,7,10]); X=(G/Lc)**(1/eta); z=(X<t[-1]*.96)&(X>t[0]*1.5); 
    for k,b in(('TR1',1.64),('TR1.0656',1.29)): print(os.path.basename(f)[4:-4],k,'1+cp %.3f eta %.3f nu %.2f'%(1+cp,eta,(1+cp)/eta),G[z],'lag',np.round(smooth(t,1-d[k][:,2]/r[:,2],X[z]),4),'formula',np.round(lagf(cp,eta,G[z],b=b),4))
for m in('Au','Cu','Al'):
    e=expo(MAT[m]); print(m,'nu',(1+e['cp'])/e['eL'],'2eta-1-cp',2*e['eL']-1-e['cp'])
    for b,Tc in(('',1.64),('_milne',1.29)):
        c=curves(m,b); G=np.array([2,3,5,7,10,13]); G=G[G<c['L'][-1]]; X=np.exp(np.interp(np.log(G),np.log(c['L']),np.log(c['t']))); print('  ',b,G,np.round(smooth(c['t'],c['lag'],X),4),np.round(lagf(e['cp'],e['eL'],G,b=Tc),4), 'missing impulse at 1,10,100,1000 t1:',[round(float(np.interp(k*c['t1'],c['t'],c['I0']-c['I'])/(np.interp(c['t1'],c['t'],c['p0'])*c['t1'])),3) for k in(1,10,100,1000) if k*c['t1']<c['t'][-1]])
