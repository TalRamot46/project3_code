import numpy as np, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, os, sys
from coll import ss
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#999','axes.labelcolor':'#333','xtick.color':'#555','ytick.color':'#555','axes.titlesize':10.5,'axes.titleweight':'bold','axes.titlelocation':'left','grid.color':'#e8e8e8'})
B,O,A='#257de0','#f47230','#00b894'; fig,ax=plt.subplots(1,3,figsize=(15,4.7))
# a
e=np.load('runs/exact_Al_0.00015_2.78_1.5.npz'); d=np.load('runs/G_Al_0.00015_2.78_1.5_transport_d0.02_rt0.npz'); a=ax[0]; x=e['xi']/e['mh']; kk=x>2e-3; x=x[kk]; T0=e['T'][0]
xx=np.r_[x[::-1],e['ms']/e['mh'],e['ms']/e['mh'],4.6]; 
for k,c in(('Tr',O),('T',B)): a.plot(xx,np.r_[e[k][kk][::-1],e[k][0],0,0],color=c,lw=2)
for q,mk in((1,'o'),(3,'x')):
    p=d['prof'][q]; t=d['tp'][q]; y=p[:,0]/t/e['mh']; ii=[np.argmin(abs(y-v)) for v in np.r_[np.linspace(.03,.99,13),1.1,1.7,2.4,3.0,3.6,4.2]]
    for j,c in((5,O),(4,B)): a.plot(y[ii],p[ii,j],mk,color=c,ms=6 if mk=='o' else 7,mfc='white' if mk=='o' else c,mew=1.4,ls='')
a.plot([],[],'o',color='#555',mfc='white',label='simulation, 1 ps'); a.plot([],[],'x',color='#555',label='simulation, 100 ps'); a.plot([],[],color='#555',lw=2,label='exact solution')
a.set(xlim=(0,4.5),ylim=(0,1.3),xlabel='mass / ablated mass  (scales with time)',ylabel='temperature / 100 eV'); a.text(.5,1.02,'radiation',color='#333'); a.text(.08,.6,'matter',color='#333'); a.axvline(e['ms']/e['mh'],color='#bbb',lw=1,ls=':'); a.text(3.42,.13,'shock',color='#555'); a.legend(frameon=False,loc='upper right'); a.set_title('a  One exact solution with all three effects')
# b
a=ax[1]
for (Ts,kf),c,l,ls in(((1,1),B,'copper, 100 eV','-'),((2.5,1),O,'copper, 250 eV','--'),((1,.1),A,'copper, 100 eV, opacity / 10',':')):
    t1,_=ss('Cu',Ts,kf); r=np.load(f'runs/Cu_r100_TR_d0.02_T{Ts:g}_k{kf:g}.npz')['o']; b=np.load(f'runs/Cu_r100_1T_d0.02_T{Ts:g}_k{kf:g}.npz')['o']; g=b[:,0]/t1; q=100*(1-r[:,2]/b[:,2]); w=np.exp(-.5*(np.subtract.outer(np.log(g),np.log(g))/.12)**2); q=(w@q)/w.sum(1); s=g>.1; a.semilogx(g[s],q[s],ls,color=c,lw=2.4 if ls!='-' else 2,label=l)
a.set(xlim=(.1,1000),ylim=(0,12.5),xlabel='time / time at which the optical depth is 1',ylabel='shock mass below equilibrium solution [%]'); a.grid(axis='y'); a.legend(frameon=False,loc='lower left'); a.set_title('b  One curve for every drive and opacity')
# c
a=ax[2]; import comp
for (mat,rows),mk,off in zip(comp.R.items(),('o','s'),(0,0)):
    r=np.array(rows)
    for j,c in((1,O),(2,A),(3,B)): a.semilogx(r[:,0],100*(r[:,j]-1),'-'+mk,color=c,lw=2,ms=6,mfc=c if mk=='o' else 'white',mew=1.5)
for c,l in((O,'patched solution (main paper)'),(A,'+ Paper 1'),(B,'+ Paper 1 + universal curve')): a.plot([],[],color=c,lw=2,label=l)
a.plot([],[],'o',color='#555',label='copper'); a.plot([],[],'s',color='#555',mfc='white',label='aluminum'); a.axhline(0,color='#999',lw=1); a.grid(axis='y'); a.set(xlim=(.45,58),ylim=(-4,19),xlabel='time [ns]',ylabel='error of the shock mass, relative to $S_8$ [%]'); a.set_xticks([.5,1,2,5,10,20,50],['0.5','1','2','5','10','20','50']); a.minorticks_off(); a.legend(frameon=False,loc='upper right'); a.set_title('c  Real copper and aluminum')
fig.tight_layout(w_pad=2.5); fig.savefig('low_opacity_test.png',dpi=170)
