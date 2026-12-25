import json,numpy as np; from scipy.optimize import least_squares
R=json.load(open('corona.json')); out=[]
for c in R:
    if c['case'][0]=='Al': continue
    r=np.array(sorted(c['rows'])); L=r[:,0]; o=dict(case=c['case'],tau=c['tau'],lamP=c['lamP'],pred=c['pred'],predy=c['predy'],L=L.tolist(),yc=r[:,3].tolist())
    for n,j in(('xi',1),('P',2)):
        v=r[:,j]; k=L>=1e3; f=lambda p:(p[0]*(1-np.exp(p[1])*L[k]**(-p[2])-p[3]*100/L[k])/v[k]-1)*L[k]**.5*1e3; q=least_squares(f,[v[-1]*1.002,0.,.5,0.],x_scale=[1e-3,.1,.05,.1]).x; d=1-v/q[0]; o[n]=d.tolist(); o[n+'_inf']=q[0]; o[n+'_s']=float(np.log(d[-3]/d[-1])/np.log(L[-1]/L[-3])); o[n+'_fit']=float(q[2])
    print(c['case'],'lamP %.3f pred %.3f'%(c['lamP'],c['pred']),'xi: inf %.6f slope %.3f fit %.3f | P inf %.6f slope %.3f fit %.3f'%(o['xi_inf'],o['xi_s'],o['xi_fit'],o['P_inf'],o['P_s'],o['P_fit']),'yc slope %.3f pred %.3f'%(np.log(o['yc'][-5]/o['yc'][-1])/np.log(L[-1]/L[-5]) if o['yc'][-1]>1e-5 else np.nan,o['predy'])); out.append(o)
json.dump(out,open('cfit.json','w'))
