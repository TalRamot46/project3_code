import warnings; warnings.filterwarnings('ignore')
import numpy as np,json
from dante_nif import dante
from data_nif import get
N=('LF','HF','ASLF1','ASLF2','ASHF'); P=json.load(open('nif_final.json')); O={}; [O.update(json.load(open(f))) for f in('FROZEN_nif_LF_HF.json','FROZEN_nif_ASLF1_ASLF2_ASHF.json')]
st=dict(LF=3.57,HF=7.78,ASLF1=5.55,ASLF2=5.53,ASHF=7.10)
def run(P,lab,cut):
    W={}
    for n in N:
        b=P[n]['base']; TG=np.array(P[n]['t']); lo,me,hi=[np.exp(np.array(b[k],float)) for k in('lo','med','hi')]; T=160*(me/2000)**(1/3.5); s=(np.log(hi)-np.log(lo))/7; d=dante(n,TG); h=(s<cut)&np.isfinite(d)&(TG>b['t0']+.35); W[n]=(TG[h],T[h],d[h])
    m=np.mean([np.log(w[1]/w[2]).mean() for w in W.values()])
    # no-memory reading: temperature from the first ~1 ns of recorded velocity (T ~ D^0.571.. T^3.5~D^2.2), held constant backwards, one common factor
    V={}
    for n in N:
        t,D=get(n); k=(t>=st[n])&(t<st[n]+1.); V[n]=np.log(D[k].mean())*2.2/3.5
    X={n:(W[n][0]<st[n]) for n in N}
    q=np.mean([V[n]-np.log(W[n][2][X[n]]).mean() for n in N])
    out=[]
    for n in N:
        k=X[n]; ld=np.log(W[n][2][k]); lt=np.log(W[n][1][k])-m
        out.append((np.mean((lt-ld)**2),np.var(ld),np.mean((V[n]-q-ld)**2),np.var(lt-ld),np.corrcoef(lt,ld)[0,1]))
    out=np.array(out); print('\n%s cut %.3f factor %.3f'%(lab,cut,np.exp(-m)))
    for n,o in zip(N,out): print('  %-6s ours %.1f | best constant per shot %.1f | no-memory constant, one factor %.1f | ours, own factor %.1f | corr %.2f'%(n,*(100*np.sqrt(o[:4])),o[4]))
    print('  all    ours %.1f | %.1f | %.1f | %.1f ;  three falling pulses: ours %.1f | %.1f | %.1f | %.1f'%(*(100*np.sqrt(out[:,:4].mean(0))),*(100*np.sqrt(out[2:,:4].mean(0)))))
run(P,'final (AS LF 1 cut to measured line)',.075); run(O,'frozen',.075); run(P,'final',.05); run(P,'final',.10)
