from p2theory import *; from p2lib import smooth; import sys
def comp(m,A,B,G):
    ok=(A[:,3]>0)&(B[:,3]>0); A,B=A[ok],B[ok]; L=get(m); u=natural(L['M']); s=A[:,0]/u['t']; T=s**L['eta']*L['depth']; G=G[(G>T[1]*1.2)&(G<T[-1]*.95)]; X=np.exp(np.interp(np.log(G),np.log(T),np.log(s))); f=lambda y:smooth(s,y,X,.1)
    print(m,'phim %.4f Tm %.3f Th %.3f C %.3f'%(L['phim'],L['Tm'],L['Th'],L['C'])); print(' T       ',G); print(' phi run ',np.round(f(1-A[:,3]/B[:,3])*100,2)); print(' phi run/ODEeq',np.round(f(1-A[:,3]/(L['Pf']*u['p']*s**L['cp']))*100,2)); print(' phi fam ',np.round(L['fam'](G/L['depth'])*100,2)); print(' 1T/ODE p',np.round(f(B[:,3]/(L['Pf']*u['p']*s**L['cp'])),4)); print(' lag run ',np.round(f(1-A[:,2]/B[:,2])*100,2)); print(' lag fam ',np.round(pist(L,L['fam'],G)*100,2)); print(' closed  ',np.round(mom(L,L['cl'],G)*100,2)); print(' dm run ',np.round(f(1-A[:,1]/B[:,1])*100,2)); print(' dm fam ',np.round(np.interp(G,L['T'],L['dm'])*100,2),flush=True)
G=np.array([.1,.14,.2,.3,.44,.6,.8,1,1.5,2,3,4,5,7,10,13,20])
if __name__=='__main__':
    for m in sys.argv[1:]:
        if m in('Be','Pb'): d=np.load(f'blind_{m}.npz'); comp(m,d['tr'],d['one'],G)
        else:
            from p2lib import load; comp(m,load(f'{m}_r100_TR_d0.01_T1_k1.npz'),load(f'{m}_r100_1T_d0.01_T1_k1.npz'),G)
