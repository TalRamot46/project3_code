"""gamma = 0: linear theory (body force + swallowed enthalpy) against the exact coupled solution."""
from exact import *
L15=json.load(open('line15.json'))
def one(pt):
    r=[x for x in L15 if x['pt']==pt]; e=Exact(Fr(r[0]['tau']),r[0]['rho0']); f=FF.FrontProblem(e.h).use_exact(float(e.h.xsi_f),float(e.h.Pf),x0=1e-12,ymin=1e-2); j=-f.c*f.xif
    pg,dg=f.first(0.0,1.0,0.0,1e-12,1e-2); pj,dj=f.first(0.0,0.0,1.0,1e-12,1e-2); R=pj/j**2; D=dj*f.Pf/j**2; out=dict(pt=pt,dPdg=pg,dxdg=dg,R=R,D=D,Pf=f.Pf,rows=[])
    for x in r:
        z=x['ex']; g=f.au*(z['Up']+j*z['xif'] if 'xif' in z else z['Up']+(-f.c)*z['mf']/z['mf0']*f.xif*z['Vp']); J=z['J']*z['Pp']/z['Pf0']
        out['rows'].append((x['ep'],z['Pm']/z['Pf0']-1,g*pg/f.Pf+R*J,g*pg/f.Pf,R*J,z['mf']/z['mf0']-1,g*dg+D*J,g*dg,D*J))
    return out
if __name__=='__main__':
    O=[]
    with Pool(2) as p:
        for o in p.imap(one,['G1','G2','G3','G4','G5']):
            O.append(o); print('ok',o['pt'],'dP/dg %.4f dlnxi/dg %.4f R %.4f D %.4f'%(o['dPdg'],o['dxdg'],o['R'],o['D']))
            for r in o['rows']: print('ok    eps %s  p-/p0-1 exact %+.4f linear %+.4f (force %+.4f, enthalpy %+.4f) | mf/mf0-1 exact %+.4f linear %+.4f (%+.4f %+.4f)'%r,flush=True)
    json.dump(O,open('lin0.json','w'))
