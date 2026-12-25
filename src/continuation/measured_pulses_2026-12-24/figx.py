import sys; sys.path[:0]=['/home/claude/w/exp']
from data import *; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.size':9,'mathtext.fontset':'cm','xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True})
f,(a,b)=plt.subplots(1,2,figsize=(8.2,3.5)); C1,C2,G='#1f5fa8','#c0392b','#8a8a8a'
o3,o5=np.load('zh_r_.3.npy'),np.load('zh_r_.5.npy'); k=o3[:,0]<2.46; a.fill_between(o3[k,0],o3[k,3],o5[k,3],color=C1,alpha=.25,lw=0,label='shock, model'); hk=o3[:,0]<1.25; a.fill_between(o3[hk,0],o3[hk,1],o5[hk,1],color=C2,alpha=.3,lw=0,label='heat front, model')
a.errorbar(ZS[:,0],ZS[:,1],.1*ZS[:,1],fmt='s',ms=3.5,mfc='w',color=C1,lw=.8,label='shock, measured'); a.errorbar(ZI[:,0],ZI[:,1],.1*ZI[:,1],fmt='^',ms=4,mfc='w',color=C2,lw=.8,label='heat front, measured'); a.set_xlim(0,2.6); a.set_ylim(0,340); a.set_xlabel('time [ns]'); a.set_ylabel(r'position [$\mu$m]'); a.legend(frameon=False,fontsize=7.5,loc='upper left'); a.set_title('(a) plastic foam, Zhang et al. 2010',fontsize=9)
x=[0,1]; me=[(34.56,.70),(42.53,2.5)]; tr=[(33.36,31.82,35.10),(41.52,39.55,43.60)]; di=[(34.56,32.91,36.22),(42.53,40.44,44.74)]
for i in x:
    b.errorbar(i-.18,me[i][0],me[i][1],fmt='s',color='k',ms=5,capsize=3,label='measured' if i==0 else None)
    for dx,(v,l,h),c,mk,n in((0,tr[i],C1,'o','transport'),(.18,di[i],C2,'D','diffusion')): b.errorbar(i+dx,v,[[v-l],[h-v]],fmt=mk,color=c,ms=5,capsize=3,mfc='w',label=n if i==0 else None)
b.set_xticks(x,['Huo et al. 2012\n156 eV','Li et al. 2009\n178 eV']); b.set_xlim(-.5,1.5); b.set_ylim(29,48); b.set_ylabel('shock velocity [km/s]'); b.legend(frameon=False,fontsize=8,loc='upper left'); b.set_title('(b) aluminum steps, measured pulses',fontsize=9); f.tight_layout(w_pad=2); f.savefig('exp_compare.png',dpi=190); f.savefig('exp_compare.pdf')
