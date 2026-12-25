import warnings; warnings.filterwarnings('ignore')
from blind import *; from drive_nova import TD
d=json.load(open('FROZEN_prediction.json')) if os.path.exists('FROZEN_prediction.json') else json.load(open('/home/claude/w/nova/FROZEN_prediction.json')); t=np.array(d['t']); T=np.array(d['T'],float); lo,hi=np.array(d['lo'],float),np.array(d['hi'],float); Dm=np.interp(t,TD[:,0],TD[:,1]); e=T/Dm-1; ok=np.isfinite(T)
print('t      ',t[ok]); print('Dante  ',np.round(Dm[ok])); print('blind  ',np.round(T[ok])); print('diff % ',np.round(100*e[ok],1)); print('blind: rms %.1f%% mean %+.1f%% max %.1f%%'%(100*np.sqrt(np.mean(e[ok]**2)),100*e[ok].mean(),100*abs(e[ok]).max()))
A=np.r_[CI,TR]; s=np.r_[.5+0*CI[:,0],1.3+0*TR[:,0]]; o=np.argsort(A[:,0]); tt=np.linspace(.25,1.9,300); X,D,_=path(A[o,0],A[o,1],s[o],2,tt); K=17.8*D**.63
for lab,a,b in(('same window',.25,1.15),('data window',.34,1.9)):
    q=(tt>=a)&(tt<=b); r=K[q]/np.interp(tt[q],TD[:,0],TD[:,1])-1; print('Kauffman law with the instantaneous velocity, %s: T from %.0f to %.0f eV, rms %.1f%%'%(lab,K[q][0],K[q][-1],100*np.sqrt(np.mean(r**2))))
sy={k:np.array(v,float) for k,v in d['sys'].items()}
for k,v in sy.items(): r=v[ok]/Dm[ok]-1; print('  variant %-13s rms %.1f%% mean %+.1f%%'%(k,100*np.sqrt(np.nanmean(r**2)),100*np.nanmean(r)))
