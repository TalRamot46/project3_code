import numpy as np, json
def ser(f,a='st',b='ms'):
    d=np.load(f); t=d[a]; m=d[b]; k=np.isfinite(m)&(m>0)&(t>0); return np.log(t[k]),np.log(m[k])
def sm(lt,lm,T,w=.08): 
    o=[]
    for x in np.log(T):
        k=abs(lt-x)<w
        if k.sum()<4: k=np.argsort(abs(lt-x))[:8]
        o.append(np.polyfit(lt[k]-x,lm[k],1)[1])
    return np.array(o)
out={}
T=np.array([.1,.2,.5,1,2,5,10,19])*1e-9; r=ser('runs2T/test1_chi1000_ref2.npz'); b=sm(*r,T)
for c in('0.3','1','3','10'):
    try: q=ser(f'runs2T/test1_chi{c}_ref2.npz')
    except Exception as e: print(c,'missing'); continue
    D=1-np.exp(sm(*q,T)-b); L=float(c)*101*(T/1e-9)**(79/96); print('T1',c,'def',D.round(4),'local slope in t',(-np.diff(np.log(D))/np.diff(np.log(T))).round(3)); out['T1_'+c]=[T.tolist(),L.tolist(),D.tolist()]
T=np.array([.02,.03,.05,.08,.12,.18,.245])*1e-9; r=ser('runs2T/line_G1_2.0_r0.25_N1000_chi1000.npz',b='sms'); b=sm(*r,T)
for c in('0.3','1','3','10','100'):
    q=ser(f'runs2T/line_G1_2.0_r0.25_N1000_chi{c}.npz',b='sms'); D=1-np.exp(sm(*q,T)-b); L=float(c)*111.6*(T/1e-9)**(32/23); print('G',c,'L',L.round(1),'def',D.round(4),'slope in L',(-np.diff(np.log(abs(D)))/np.diff(np.log(L))).round(3)); out['G_'+c]=[T.tolist(),L.tolist(),D.tolist()]
json.dump(out,open('mem.json','w'))
