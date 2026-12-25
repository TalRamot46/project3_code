import warnings; warnings.filterwarnings('ignore')
import sys
from infer import *; from data_nif import get,tend,RAW; import json,time,hashlib
TG=np.round(np.arange(.4,14.01,.2),2); out={}
print('launch time prior 1.3 +- 0.8 ns for every shot (broad); 2% error in D; T from p = 20 Mbar (T/160 eV)^3.5')
for n in sys.argv[1].split(','):
    t,D=get(n); te=tend(n); r=dict(t=TG.tolist())
    for lab,kw in (('base',{}),('G0.4',dict(G=.4)),('G0.75',dict(G=.75)),('noabl',dict(mrate=0.)),('abl2',dict(mrate=4.)),('t0prior2',dict(t0=(2.2,.8)))):
        q=Inv(t,D,te,**{**dict(t0=(1.3,.8)),**kw}).best(); b=q.band(TG); r[lab]=dict(lo=b[0].tolist(),med=b[1].tolist(),hi=b[2].tolist(),t0=float(q.th[0]),t0s=float(np.sqrt(q.C[0,0])),cost=float(q.c),chi=float(np.sqrt(np.mean((q.y-q.f)**2))))
    out[n]=r; b=r['base']; lo,med,hi=[p2T(np.exp(np.array(b[k]))) for k in('lo','med','hi')]; k=[int(np.argmin(abs(TG-v))) for v in(1.,1.4,2.,2.6,3.2,4.,5.,6.,7.,8.,10.,12.)]
    print('\n%s launch %.2f+-%.2f, chi %.2f, breakout %.2f'%(n,b['t0'],b['t0s'],b['chi'],te)); print(' t   ',TG[k]); print(' T   ',np.round(med[k])); print(' +-% ',np.round(100*(hi-lo)[k]/2/med[k],1)); 
    for l in('G0.4','G0.75','noabl','abl2','t0prior2'): print('  %-9s'%l,np.round(p2T(np.exp(np.array(r[l]['med'])))[k]),'launch %.2f'%r[l]['t0'])
j=json.dumps(out); open('FROZEN_nif_%s.json'%sys.argv[1].replace(',','_'),'w').write(j); print('\nfrozen',time.strftime('%F %T'),hashlib.md5(j.encode()).hexdigest())
