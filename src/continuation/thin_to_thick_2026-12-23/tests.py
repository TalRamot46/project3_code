from p2theory import *; from p2lib import curves,smooth,U; import json
G0=np.array([1,1.5,2,3,4,5,7,10,13,20.]); pr=lambda n,a:print('   %-9s'%n,np.round(np.asarray(a)*100,2))
def show(name,L,G,sim):
    print(name,'phim %.4f at %.3f C %.3f x %.4f s %.4f Tx %.2f Tha %.3f Th %.3f'%(L['phim'],L['Tm'],L['C'],L['x'],L['s'],L['Tx'],L['Tha'],L['Th'])); print('   T        ',G); pr('run',sim); pr('family',pist(L,L['fam'],G)); pr('closed',mom(L,L['cl'],G)); pr('closed-a',mom(L,L['cla'],G))
for m in('Au','Cu','Al'):
    for b,bn in((1.,''),(1.0656,'_milne')):
        c=curves(m,bn); G=G0[G0<c['L'][-1]*.97]; X=np.exp(np.interp(np.log(G),np.log(c['L']),np.log(c['t']))); show(m+(bn or ' marshak'),get(m,0.,b),G,smooth(c['t'],c['lag'],X))
for m,tau in(('Au',.122957),('Cu',.1),('Cu',-.1)):
    d=np.load(U+f'runs/tau_{m}_{tau:g}_r100_d0.02.npz'); L=get(m,tau); u=natural(L['M']); t=d['1T'][:,0]
    # optical depth from the exact scaling: That=(t/t*)^eta with T0=(t/1ns)^tau -> natural time computed at each t
    # exact power law: depth = depth0 * c t^eta ; normalise with natural units at T0(t)
    al,b=L['M']['al'],L['M']['b']
    def That(t):
        q=natural(L['M'],t**tau); return (t/q['t'])**expo(L['M'],0.)['eL']
    Th=np.array([That(v) for v in t]); sl=np.polyfit(np.log(t),np.log(Th),1); 
    G=np.array([1,1.5,2,3,4,5,7,10.]); T=Th*L['depth']; G=G[(G>T[0])&(G<T[-1]*.95)]; X=np.exp(np.interp(np.log(G),np.log(T),np.log(t))); show(f'{m} tau={tau} slope {sl[0]:.4f} eta {L["eta"]:.4f}',L,G,smooth(t,1-d['TR1'][:,2]/d['1T'][:,2],X)); print('   phi run/fam', np.round(smooth(t,1-d['TR1'][:,3]/d['1T'][:,3],X)*100,2),np.round(L['fam'](G/L['depth'])*100,2))
S=json.load(open(U+'stored.json')); from p2lib import C as CC
for m,s in(('Cu','cu'),('Al','al')):
    L2=get(m,0.,1.,'_2T'); L=get(m); T=np.array([v[0] for v in S[s+'_sn8']]); G=CC[m][0]*T**CC[m][1]; q=lambda r:np.array([1-S[f'{s}_{r}'][i][1]/S[s+'_chi1000'][i][1] for i in range(T.size)]); print(m,'targets',T); print('   T',np.round(G,2)); pr('S8',q('sn8')); pr('family',pist(L,L['fam'],G)); pr('closed',mom(L,L['cl'],G)); pr('2T run',q('2T')); pr('2T fam',pist(L2,L2['fam'],G)); print('   ratio',np.round(q('2T')/q('sn8'),3),np.round(pist(L2,L2['fam'],G)/pist(L,L['fam'],G),3)); print('   phi 2T',np.round(L2['phi']*100,2),'\n   phi TR',np.round(L['phi']*100,2))
