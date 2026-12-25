import numpy as np
e=np.load('runs/exact_Al_0.00015_2.78_1.5.npz'); d=np.load('runs/G_Al_0.00015_2.78_1.5_transport_d0.005_rt0.npz'); k=len(d['tp'])-1; t=d['tp'][k]; p=d['prof'][k]; o=d['o'][-1]
print(d['tp'],o[0],'sim/exact mh %.4f ms %.4f T0 %.4f Es %.4f F0 %.4f'%(o[1]/o[0]/e['mh'],o[2]/o[0]/e['ms'],o[5]/e['T'][-1],(o[6]/1.3718e-8)**.25/e['Tr'][-1],o[7]/e['F'][-1]))
y=p[:,0]/t/e['mh']; z=(y>.01)&(y<.97); xi=p[z,0]/t; I=lambda A:np.interp(-np.log(xi),-np.log(e['xi']),A)
for n,s,x in(('Tm',p[z,4],I(e['T'])),('Tr',p[z,5],I(e['Tr'])),('p',p[z,2],I(e['P'])),('rho',p[z,1],1/I(e['V'])),('f',p[z,6],I(e['f']))): print(n,'rms %.4f max %.4f'%(np.sqrt(np.mean((s/x-1)**2)),abs(s/x-1).max()))
zz=(y>1.1)&(p[:,0]/t<.93*e['ms']); print('shocked p ratio mean %.4f std %.4f rho %.4f'%((p[zz,2]/e['P'][0]).mean(),(p[zz,2]/e['P'][0]).std(),(p[zz,1]*e['V'][0]).mean()), 'eps',e['mh']/e['ms'],'Tm/Tr at y=.5',I(e['T']/e['Tr'])[np.argmin(abs(y[z]-.5))])
