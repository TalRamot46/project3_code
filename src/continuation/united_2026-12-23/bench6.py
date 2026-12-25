"""all six benchmarks: patched solution, + mass-ratio correction, + transport lag (closed formula and full family), against S8"""
import os,sys,json; sys.path[:0]=['/home/claude/w/thy','/home/claude/w/uni','/home/claude/w/fd/scripts']; os.chdir('/home/claude/w/thy')
from p2theory import *; from paper1_figs import C; import p2lib as q
G=json.load(open('/home/claude/w/one/gold_sn8.json')); S=json.load(open(q.U+'stored.json')); OM={1:0.,2:0.,3:.5,4:-.5,5:0.,6:0.}; ML={1:('Au',0.),2:('Au',.122957),3:('Au',0.),4:('Au',0.),5:('Cu',0.),6:('Al',0.)}
def rows(te):
    if te==5: s=[(v[0],v[2],v[1]) for v in S['cu_sn8']]
    elif te==6: s=[(v[0],v[2],v[1]) for v in S['al_sn8']]
    else: g=G['3_sn8' if te==3 else f'{te}_cold_sn8']; s=list(zip(*g))
    c=sorted([x for x in C if x['test']==f'test{te}' and x['r2'] is None],key=lambda x:x['t']); tc=np.log([x['t'] for x in c]); L=get(*ML[te]); out=[]
    if te==3:
        from pat import patched; from t5core import curves0; from ex import MAT as MM
        L0,p0,_=curves0('Au',False); P3=patched(dict(MM['Au']),19.32,.5,L['cp'],float(p0(1.)),[x[0] for x in s]); c=[dict(t=x[0],pat=P3[i],full=P3[i],eps=.005) for i,x in enumerate(s)]; tc=np.log([x[0] for x in s])
    for t,mh,ms in s:
        if t<c[0]['t']*.99 or t>c[-1]['t']*1.01: continue
        f=lambda k:np.exp(np.interp(np.log(t),tc,np.log([x[k] for x in c]))) if te!=0 else 0
        # interpolate in log-log with the slope of the patched solution
        pat,full,eps=f('pat'),f('full'),f('eps')
        u=natural(L['M'],t**ML[te][1]); T=(t/u['t'])**expo(L['M'],0.)['eL']*L['depth']; ex=2*(1-OM[te])/(2-OM[te])
        lc=1-(1-mom(L,L['cl'],[T])[0])**ex; lf=1-(1-pist(L,L['fam'],[T])[0])**ex; out.append((t,T,eps,pat/ms,full/ms,full*(1-lc)/ms,full*(1-lf)/ms))
    return np.array(out)
if __name__=='__main__':
    print('  t  depth eps | patched  +eps  +closed  +family  (ratio to S8)')
    for te in range(1,7):
        r=rows(te); print('Test',te,ML[te],'omega',OM[te]); print(np.round(r,4))
