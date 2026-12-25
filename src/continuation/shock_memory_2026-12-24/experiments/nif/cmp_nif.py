from dante_nif import dante; from infer import p2T; import json,numpy as np
P={}; [P.update(json.load(open(f))) for f in('FROZEN_nif_LF_HF.json','FROZEN_nif_ASLF1_ASLF2_ASHF.json')]; allr=[]; W=[]
for n in('LF','HF','ASLF1','ASLF2','ASHF'):
    b=P[n]['base']; t=np.array(P[n]['t']); lo,med,hi=[p2T(np.exp(np.array(b[k],float))) for k in('lo','med','hi')]; s=(hi-lo)/2/med; D=dante(n,t); h=(s<.075)&np.isfinite(D)&(t>b['t0']+.35); r=np.log(med/D); allr.append((n,t[h],r[h],s[h])); W.append(r[h])
    k=np.where(h)[0][::3]; print('%-6s heard %.1f-%.1f ns'%(n,t[h][0],t[h][-1])); print('   t   ',t[k]); print('   shock',np.round(med[k])); print('   Dante',np.round(D[k])); print('   mean offset %+.1f%%  scatter about it %.1f%%'%(100*r[h].mean(),100*r[h].std()))
m=np.mean([w.mean() for w in W]); print('one common factor for all shots: %.3f ; rms after it %.1f%%'%(np.exp(-m),100*np.sqrt(np.mean([np.mean((w-m)**2) for w in W]))),' absolute rms %.1f%%'%(100*np.sqrt(np.mean([np.mean(w**2) for w in W]))))
