import sys; sys.path[:0]=['/home/claude/w/fd/scripts','/home/claude/w/thy','/home/claude/w/uni']
from paper1_figs import *; import pickle; from matplotlib.lines import Line2D
W=__import__('pathlib').Path('/home/claude/w'); O=pickle.load(open('/home/claude/w/snap/figsnap.pkl','rb')); OUT=W/'fd/paper_shock/figs'
def fig():
    f,(a,b,c)=plt.subplots(1,3,figsize=(7.1,2.75))
    for n,col,off,lab in(('late drop',RD,1.,'drop'),('decay in steps',BL,.0,'steps')):
        d=O[n]; t,p=d['tr']; k=np.isfinite(p)&(t>.05); a.plot(t[k],p[k]+off*.45,color=col); A,B=d['a'],d['b']; g=np.r_[np.linspace(.06,.985,19)]; a.plot(g,np.interp(g,A,B)+off*.45,'o',color=col,mfc='w',mew=1.1,ms=4)
    z=O['late drop']['z0']; a.axvspan(z,1,color='.92',lw=0); a.set_xlim(0,1); a.set_ylim(0,1.62); a.set_xlabel(r"time $t'/t$"); a.set_ylabel(r'pressure $p/p_0$'); a.text(.30,1.50,'(shifted by 0.45)',fontsize=6.8,color=RD); a.text(.66,.42,'not heard\nby the shock',fontsize=6.8,color='.3'); a.legend(handles=[Line2D([],[],color='k',label='drive'),Line2D([],[],color='k',marker='o',mfc='w',ls='none',ms=4,label='from one snapshot')],loc='lower left',fontsize=6.8,bbox_to_anchor=(.0,.58))
    for i,col,n in((5,BL,'copper'),(6,GR,'aluminum')):
        d=O[i]; b.plot(*d['run'],color=col,label=n); x=np.geomspace(d['t0']*1.25,48,10); b.plot(x,np.exp(np.interp(np.log(x),np.log(d['two'][0]),np.log(d['two'][1]))),'o',color=col,mfc='w',mew=1.1,ms=4.4); b.plot(x*1.13,np.exp(np.interp(np.log(x*1.13),np.log(d['one'][0]),np.log(d['one'][1]))),'x',color=col,mew=1.1,ms=4)
    b.set_xscale('log'); b.set_yscale('log'); b.set_xlim(1,60); b.set_ylim(1,9); b.set_xticks([1,3,10,50],['1','3','10','50']); b.set_yticks([1,2,5],['1','2','5']); b.minorticks_off(); b.set_xlabel(r"time $t'$ [ns]"); b.set_ylabel(r'pressure [Mbar]'); h,l=b.get_legend_handles_labels(); b.legend(handles=h+[Line2D([],[],color='k',marker='o',mfc='w',ls='none',ms=4.4,label=r'from $\rho$ and $p$'),Line2D([],[],color='k',marker='x',ls='none',ms=4,label=r'from $\rho$ alone')],loc='lower left',fontsize=6.8)
    d=O['info-0.45']; t=d['tk']; k=(t>.0)&(t<.95)
    for q,col,ls,n in(('path',OR,'-','path of the shock'),('density',PU,'--',r'$\rho$'),('both',BL,'-',r'$\rho$ and $p$'),('dens_path',GR,'-.',r'$\rho$ and the path')): c.plot(t[k],100*d[q][k],color=col,ls=ls,label=n)
    c.set_yscale('log'); c.set_ylim(.8,300); c.set_yticks([1,3,10,30,100],['1','3','10','30','100']); c.minorticks_off(); c.set_xlim(0,1); c.set_xlabel(r"time $t'/t$"); c.set_ylabel('uncertainty of the drive [%]'); c.legend(loc='upper left',fontsize=6.8)
    for x,s,u in((a,'(a)',.86),(b,'(b)',.84),(c,'(c)',.86)): tag(x,s,u,.97 if x is not c else .12)
    f.tight_layout(w_pad=.7); OUT.mkdir(parents=True,exist_ok=True); f.savefig(OUT/'fig_snap.pdf'); f.savefig(W/'img/p4_fig_snap.png',dpi=130)
fig()
