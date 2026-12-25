from dante_nif import dante; from infer import *; from data_nif import get,tend; import json
P={}; [P.update(json.load(open(f))) for f in('FROZEN_nif_LF_HF.json','FROZEN_nif_ASLF1_ASLF2_ASHF.json')]; N=('LF','HF','ASLF1','ASLF2','ASHF'); lab=dict(LF='LF',HF='HF',ASLF1='AS LF 1',ASLF2='AS LF 2',ASHF='AS HF')
def rms(L): m=np.mean([np.nanmean(w) for w in L]); return np.exp(-m),100*np.sqrt(np.mean([np.nanmean((w-m)**2) for w in L]))
def med(n): b=P[n]['base']; t=np.array(P[n]['t']); lo,me,hi=[p2T(np.exp(np.array(b[k],float))) for k in('lo','med','hi')]; return t,me,(hi-lo)/2/me,b['t0']
heard={}; 
for n in N: t,me,s,t0=med(n); heard[n]=(s<.075)&np.isfinite(dante(n,t))&(t>t0+.35)
def naive(n,t): tt,D=get(n); q=np.polyfit(np.log(tt),np.log(D),3); d=np.exp(np.polyval(q,np.log(t))); d=np.where((t>=tt[0])&(t<=tt[-1]),d,np.nan); return p2T(1.05*d*(d-C0)/S)
print('1) naive: temperature from the shock pressure at the same time')
for w in('heard window','whole record'):
    A,B=[],[]
    for n in N:
        t,me,s,t0=med(n); tt,D=get(n); k=(heard[n] if w[0]=='h' else np.isfinite(dante(n,t)))&(t>=tt[0])&(t<=tt[-1]); A.append(np.log(naive(n,t)[k]/dante(n,t)[k])); B.append(np.log(me[k]/dante(n,t)[k]))
    print('   %-13s naive: factor %.3f rms %.1f%% | reconstruction at the same points: factor %.3f rms %.1f%%'%(w,*rms(A),*rms(B)))
print('2) which Dante curve does each shock record choose? rms after the common factor 1.115 [%]'); print('            '+'  '.join('%7s'%n for n in N))
for n in N:
    t,me,s,t0=med(n); print('   %-8s'%n,'  '.join('%7.1f'%(100*np.sqrt(np.nanmean(np.log(me[heard[n]]*1.115/dante(m,t[heard[n]]))**2))) for m in N))
print('3) forward: Dante temperature / f -> velocity of the shock, all times'); 
def forward(n,f,cut=None):
    t=np.arange(.3,15.,.05); T=dante(n,t); k=np.isfinite(T); t,T=t[k],T[k]; j=np.argmax(T>70) if n!='LF' else 0; t,T=t[j:],T[j:]; x,a,mf,st=fwd(np.r_[t[0]-.2,t,60.],np.r_[1.,T2p(T/f),T2p(T[-1]/f)],tmax=22.); return x,a
for f in(1.,1.06,1.115,1.17):
    E=[];o=''
    for n in N: tt,D=get(n); x,a=forward(n,f); d=Doft(x,a,tt,13); e=np.log(d/D); E.append(e); o+=' %s %+.1f%% (rms %.1f, breakout %+.2f ns)'%(n,100*e.mean(),100*np.sqrt(np.mean(e**2)),np.interp(192.,x,a)+3/d[-1]-tend(n))
    print('   f %.3f rms %.1f%% |'%(f,100*np.sqrt(np.mean([np.mean(e**2) for e in E]))),o)
