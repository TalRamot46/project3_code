import sys; from binm import *
def fr(path,t,w=.06):
    d=np.load(path); s=np.log(d['st']/(t*1e-9)); k=abs(s)<w
    if k.sum()<4: k=np.argsort(abs(s))[:6]
    out=[]
    for a in('mh','ms'):
        y=np.log(d[a][k]); ok=np.isfinite(y); c=np.polyfit(s[k][ok],y[ok],1); out.append(float(np.exp(c[1]))); 
    return out
if __name__=='__main__':
    B=json.load(open('binm.json')); import glob
    for f in sorted(glob.glob(sys.argv[1])):
        n=f.split('/')[-1]; te=n[:5]; r=n.split('_r2')[1].split('_')[0]; r2=None if r=='same' else float(r); 
        for m in B[f'{te}_{r2}']:
            try: mh,ms=fr(f,m['t'])
            except Exception as e: continue
            if np.load(f)['st'][-1]<m['t']*.99e-9: continue
            print('ok %s t %4.1f | sim/ patched %.4f f1 %.4f jump %.4f full %.4f | heat %+.4f model %+.4f'%(n[:-4],m['t'],ms/m['pat'],ms/m['f1'],ms/m['jump'],ms/m['full'],mh/m['mf']-1,m['lead']))
