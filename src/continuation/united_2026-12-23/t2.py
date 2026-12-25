from ex import *
e=np.load('/home/claude/w/uni/runs/ex3_Al_0.0004_2.78_1.44141.npz'); print(e.files); x=e['xi']; print('xf',e['xf'],'ms',e['ms'],'F0/FS',e['F'][-1]/FS,'Tr0^4',e['Tr'][-1]**4,'f0',e['f'][-1],'bs',(.25*2.44141-e['F'][-1]/FS)/e['Tr'][-1]**4)
y=x/float(e['xf']); 
for v in(1.,.9,.6,.3,.1,.05,.03,.01,1e-3): i=np.argmin(abs(y-v)); print('%.3g'%v,'T %.4f Tr %.4f f %.4f F %.4f V %.4g P %.4g'%(e['T'][i],e['Tr'][i],e['f'][i],e['F'][i]/FS,e['V'][i],e['P'][i]))
s=Ex(dict(MAT['Al']),0.,4e-4,2.78,2.44141**.25); L_.setf(s.F[0].size,s.F[0],s.F[1])
z=np.log(y[::-1]); zz,i=np.unique(z,return_index=True); s.F=(zz,e['f'][::-1][i]); L_.setf(s.F[0].size,s.F[0],s.F[1]); s.f0=float(e['f'][-1]); s.bs=(.25*2.44141-e['F'][-1]/FS)/e['Tr'][-1]**4
print(s.bc(float(e['xf']),float(e['ms']),.01),s.xs,s.S0/FS,s.Wt0/s.f0,s.ta,s.taus,s.res(),s.jump)
o=s.o
for v in(.9,.6,.3,.1,.05,.03,.02): i=np.argmin(abs(o[:,1]/s.xf-v)); print('%.3g'%v,'T %.4f F %.4f V %.4g P %.4g'%(s.T(o[i,4],np.exp(o[i,2])),o[i,5]/FS,np.exp(o[i,2]),o[i,4]))
s.sweep(1.); print('after sweep f0 %.4f bs %.4f'%(s.f0,s.bs)); 
for v in(1.,.6,.3,.1,.03,.001): print(v,np.interp(np.log(v),*s.F),np.interp(np.log(v),zz,e['f'][::-1][i] if 0 else e['f'][::-1][np.unique(z,return_index=True)[1]]))
