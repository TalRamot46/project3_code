import json,numpy as np
S='/home/claude/w/p3/results/continuation/paper2/sim/'; F=json.load(open('/home/claude/w/p3/results/continuation/paper2/family.json')); C={(m['test'],m['t'],m['r2']):m for m in json.load(open('cmpc.json'))}
def half(d):
    m=d['m']; mc=m-.5*np.diff(m,prepend=0.0); ex=d['rho']/19.32-1; k=np.where(ex>3)[0][-1]; h=.5*np.median(ex[max(k-12,0):k-1]); j=np.where(ex>h)[0][-1]; return float(np.interp(-h,-ex[j:j+2],mc[j:j+2]))
P1,X1=.3872046,.4278148
for L in('100','1000','1000_h2','10000'):
    f=F['%g'%float(L.split('_')[0])]; Th=np.array(f['prof']['Theta']); xi=np.array(f['prof']['xi']); y3=float(np.interp(-.3,-Th[xi>.8*f['xi_f']],xi[xi>.8*f['xi_f']]))
    for t in(.5,1.0,2.0):
        d=np.load(S+f'L{L}_{t:.3f}ns.npz'); tt=float(d['t'])*1e9; m=C['test1',t,None]; ms=half(d); mp=m['pat']*(tt/t)**.77604*np.sqrt(f['Pf']/P1); mm=m['mf']*(tt/t)**.515625/X1*y3; T=d['T_material']; Ts=1.160451812e6; mc=d['m']-.5*np.diff(d['m'],prepend=0.0); j=np.where(T>.3*Ts)[0]; j=j[mc[j]<1.3*mm][-1]; mh=float(np.interp(-.3*Ts,-T[j:j+2],mc[j:j+2])); lead=(1+m['lead'])*m['y3'][1]/m['y3'][0]
        print(L,t,'shock sim/patched %.4f with first-order %.4f | heat sim/model %.4f with lead %.4f'%(ms/mp,ms/mp/(m['full']/m['pat']),mh/mm,mh/mm/lead))
