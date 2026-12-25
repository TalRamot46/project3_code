"""theory curves for the comparison with experiments"""
import os; exec(open('/home/claude/w/one/t8.py').read().rsplit("if __name__=='__main__'",1)[0])
import json,sys
TT=np.array([1.1,1.3,1.6,2.,2.4,2.8]); out=dict(T=TT.tolist(),D={}); q=[.8,1.,2.,2.4]
R=[shock(float(T),ts=np.array(q),D=None) for T in TT]; out['q']=q; out['D']=[r['D'].tolist() for r in R]; out['eps']=[r['eps'].tolist() for r in R]
for m in('Al','Be'):
    L,mf,m3,p,rg=fam0(m); a=[]
    for T in TT: u=natural(L['M'],T); a.append([float(np.exp(m3(np.log(t/u['t'])))*u['m']/t*m3(np.log(t/u['t']),1)*1e3) for t in(.5,.7,1.,1.5)])
    out['rate_'+m]=a
json.dump(out,open('/home/claude/w/one/exp6.json','w')); print(json.dumps(out))
