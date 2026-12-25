"""Deficit of the ablation pressure at a given t/t_eq from the family of similarity solutions (two-temperature diffusion, Marshak bath), against the runs of the main paper.  No simulation enters the theory."""
import os,sys; sys.path[:0]=['/home/claude/w/thy','/home/claude/w/uni','/home/claude/w/fd/scripts','/home/claude/w/p3/src']; os.chdir('/home/claude/w/thy')
from p2theory import *; import paper_validity as pv, json
ML={1:('Au',0.),2:('Au',.122957),3:('Au',0.),4:('Au',0.),5:('Cu',0.),6:('Al',0.)}
G={m:get(m,mode='_2T') for m in('Au','Cu','Al')}; GT={m:get(m) for m in G}
S={i:pv.Solution(i) for i in(1,3,5,6)}
if __name__=='__main__':
    X=np.array([.2,.4,1,2.5,5,7,10,20,50,100,200])
    print('t/t_eq           ',X)
    for i,m in((1,'Au'),(5,'Cu'),(6,'Al')):
        L=G[m]; LT=GT[m]; s=S[i]; t=np.array([s.time_of(x) for x in X]); T=np.array([s.depth(x) for x in t]); u=natural(L['M']); T2=(t/u['t'])**L['eta']*L['depth']; print(m,'depth',np.round(T,2),'(theory module',np.round(T2,2),')')
        print('   deficit 2T diffusion [%]',np.round(100*L['fam'](T2/L['depth']),1)); print('   deficit transport    [%]',np.round(100*LT['fam'](T2/LT['depth']),1))
        l=mom(L,L['fam'],T2); lp=pist(L,L['fam'],T2); print('   lag 2T: impulse law',np.round(100*l,2)); print('           hydro      ',np.round(100*lp,2)); print('   coefficient lag*(t/t_eq)^(2/3):',np.round(lp*X**(2/3),3)); print('   phi_m %.3f Th %.2f'%(L['phim'],L['Th']))
