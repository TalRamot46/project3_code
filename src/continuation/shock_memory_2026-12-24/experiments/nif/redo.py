import warnings; warnings.filterwarnings('ignore')
from infer import *; from data_nif import get,tend; from dante_nif import dante; import json
N=('LF','HF','ASLF1','ASLF2','ASHF'); P={}; [P.update(json.load(open(f))) for f in('FROZEN_nif_LF_HF.json','FROZEN_nif_ASLF1_ASLF2_ASHF.json')]
t,D=get('ASLF1'); k=t>5.5; print('AS LF 1, only the measured line (t > 5.5 ns), %d columns'%k.sum()); TG=np.array(P['LF']['t']); q=Inv(t[k],D[k],tend('ASLF1'),t0=(1.3,.8)).best(); b=q.band(TG); P['ASLF1']=dict(t=TG.tolist(),base=dict(lo=b[0].tolist(),med=b[1].tolist(),hi=b[2].tolist(),t0=float(q.th[0])))
json.dump(P,open('nif_final.json','w')); start=dict(LF=3.57,HF=7.78,ASLF1=5.55,ASLF2=5.53,ASHF=7.10)
def temp(p,t,t0,law):
    if law=='T^3.5': return 160*(p/2000)**(1/3.5)
    return 100*(p/386.*(np.maximum(t-t0,.1)/2.)**.1)**(1/3.15)          # shape of Baker et al.; constant arbitrary, equal to the first law at 100 eV, 2 ns
for law in('T^3.5','T^3.15 t^-0.1'):
    R={}
    for n in N:
        b=P[n]['base']; lo,me,hi=[np.exp(np.array(b[k],float)) for k in('lo','med','hi')]; T=temp(me,TG,b['t0'],law); s=(np.log(hi)-np.log(lo))/2/3.5; d=dante(n,TG); h=(s<.075)&np.isfinite(d)&(TG>b['t0']+.35); R[n]=(TG[h],T[h],d[h],s[h])
    L=[np.log(r[1]/r[2]) for r in R.values()]; m=np.mean([l.mean() for l in L]); f=np.exp(-m); print('\nlaw p ~',law,': common factor %.3f, per shot'%f,{n:round(float(np.exp(-l.mean())),3) for n,l in zip(N,L)},'rms all %.1f%%'%(100*np.sqrt(np.mean([np.mean((l-m)**2) for l in L]))))
    e=[]; 
    for n in N: r=R[n]; k=r[0]<start[n]; x=np.log(r[1][k]*f/r[2][k]); e.append(np.mean(x**2)); i=np.where(k)[0][::3]; print('  %-6s heard %.1f-%.1f, before the record (%.1f): rms %.1f%% scatter in shape %.1f%% | Dante %s shock %s'%(n,r[0][0],r[0][-1],start[n],100*np.sqrt(e[-1]),100*np.std(np.log(r[1]/r[2])),np.round(r[2][i]),np.round(r[1][i]*f)))
    print('  before the record, all shots: %.1f%%'%(100*np.sqrt(np.mean(e))))
