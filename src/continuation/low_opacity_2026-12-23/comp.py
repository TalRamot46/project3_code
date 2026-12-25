import numpy as np, json, os
S=json.loads(open('/home/claude/w/uni/stored.json').read())
d=json.load(open('/home/claude/w/new/cmpc.json')); 
def sm(t,r,x): return np.exp(np.mean([np.interp(np.log(x*q),np.log(t),np.log(r)) for q in np.geomspace(.87,1.15,9)])) if x<45 else np.exp(np.mean([np.interp(np.log(x*q),np.log(t),np.log(r)) for q in np.geomspace(.85,1.,5)]))
R={}
for mat,te,s in(('Cu','test5','cu'),('Al','test6','al')):
    for dl in(('0.02','0.01') if __name__=='__main__' else ('0.02','0.01')):
        fn=[f'/home/claude/w/uni/runs/{mat}_r100_{k}_d{dl}_T1_k1.npz' for k in('TR','1T')]
        if not all(map(os.path.exists,fn)): continue
        R[mat]=[]
        a,b=[np.load(f)['o'] for f in fn]; ok=b[:,0]>.02; print(mat,'mesh',dl)
        for i,m in enumerate([m for m in d if m['test']==te and m['r2'] is None]):
            t=m['t']; j=[r[0] for r in S[s+'_sn8']].index(t); sn=S[s+'_sn8'][j]; im=np.mean([S[f'{s}_imc{q}'][j] for q in(1,2,3)],axis=0); P=sm(b[ok,0],a[ok,2]/b[ok,2],t); H=sm(b[ok,0],a[ok,1]/b[ok,1],t); h1=S[s+'_chi1000'][j]
            p=m['pat']*1e3; f=m['full']*1e3
            R[mat].append((t,p/(sn[1]*1e3),f/(sn[1]*1e3),f*P/(sn[1]*1e3)))
            print('  t %4g ns | shock mass / S8: patched %.3f, +Paper 1 %.3f, +Paper 1+universal %.3f (IMC %.3f) | universal factor %.4f | heat front factor %.4f; S8/1T %.4f'%(t,p/(sn[1]*1e3),f/(sn[1]*1e3),f*P/(sn[1]*1e3),f*P/(im[1]*1e3),P,H,sn[2]/h1[2]))
