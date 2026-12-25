"""new figures of the united paper: fig_teq, fig_comb, fig_six"""
import sys; sys.path[:0]=['/home/claude/w/fd/scripts','/home/claude/w/one','/home/claude/w/thy','/home/claude/w/uni','/home/claude/w/cross']
from paper3_figs import *; import json; D=json.load(open('/home/claude/w/cross/final.json'))
def fig_teq():
    f,(a,b)=plt.subplots(1,2,figsize=(7.1,2.7)); 
    for m in('Au','Cu','Al','Be','Pb'):
        c,n,mk=MC[m]; d=D['teq'][m]; q=np.array(d['q']); a.plot(q,d['TR'],color=c,label=n); 
        z=g2.run(m); X=np.geomspace(max(.12,z['T'][1]*1.2),min(18,z['T'][-1]*.93),14); X=X[d['K']*X**2<30]; a.plot(d['K']*X**2,100*(1-g2.at(z,'r',X,.3 if m=='Be' else .12)),mk,color=c,mfc='w',mew=1.1,ms=4)
        if 'T2' in d: b.plot(q,d['T2'],color=c)
    for i,m,mk in(('1','Au','o'),('3','Au','s'),('5','Cu','D'),('6','Al','P')):
        r=D['runs'][i]; k=np.array(r['q'])<200; b.plot(np.array(r['q'])[k],100*np.array(r['run'])[k],mk,color=MC[m][0],mfc='w',mew=1.1,ms=4.6,label='Test '+i); o=np.argsort(r['q']); b.plot(np.array(r['q'])[o],100*np.array(r['lth'])[o],color=MC[m][0],ls='--',lw=1.1); b.plot(r['q'],100*np.array(r['lag']),mk,color=MC[m][0],ms=4.4)
    for x,t in((a,'(a)'),(b,'(b)')): x.set_xscale('log'); x.set_xlim(.1,30) if x is a else x.set_xlim(.8,300); x.set_xlabel(r'equilibration parameter $t/t_{\rm eq}$')
    a.set_xticks([.1,.3,1,3,10,30],['0.1','0.3','1','3','10','30']); b.set_xticks([1,3,10,30,100,300],['1','3','10','30','100','300']); a.minorticks_off(); b.minorticks_off(); a.set_ylim(-3,32); b.set_ylim(-.8,15); a.set_ylabel(r'pressure deficit $\varphi$ [%]'); b.set_ylabel(r'pressure deficit, shock lag [%]'); a.legend(loc='lower left',fontsize=7,title='transport'); h,l=b.get_legend_handles_labels(); b.legend(handles=h+[Line2D([],[],color='k',label='deficit, theory'),Line2D([],[],color='k',ls='--',lw=1.1,label='lag, theory')],loc='upper right',fontsize=7,title='two-temperature diffusion'); tag(a,'(a)',.9,.97); tag(b,'(b)',.03,.12); f.tight_layout(w_pad=1.2); save(f,'fig_teq')
def fig_comb():
    f,a=plt.subplots(figsize=(3.4,2.6))
    for m in('Au','Cu','Al'):
        c,n,mk=MC[m]; d=D['comb'][m]; a.plot(d['Gf'],d['th_solid'],color=c); a.plot(d['Gf'],d['th_dense'],color=c,ls=':'); a.plot(d['G'],d['solid'],mk,color=c,ms=4.4,label=n); a.plot(d['G'],d['dense'],mk,color=c,mfc='w',mew=1.1,ms=4.4)
    lx(a,1.3,22,[1.5,3,5,10,20]); a.set_yscale('log'); a.set_ylim(.8,16); a.set_yticks([1,2,5,10],['1','2','5','10']); a.minorticks_off(); a.set_ylabel(r'shock lag $\ell$ [%]'); h,l=a.get_legend_handles_labels(); a.legend(handles=h+[Line2D([],[],color='k',marker='o',ms=4.4,label=r'$\rho_0$'),Line2D([],[],color='k',ls=':',marker='o',mfc='w',ms=4.4,label=r'$100\,\rho_0$')],loc='lower left',fontsize=7); f.tight_layout(); save(f,'fig_comb')
def fig_six():
    f,(a,b)=plt.subplots(1,2,figsize=(7.1,2.5),sharey=True)
    for te in range(1,7):
        v=D['six'][str(te)]; c,mk,n=TC[te]; a.plot(v['t'],100*(np.array(v['patched'])-1),mk+'-',color=c,mfc='w',ms=4.5,label=n); y=v['closed'] if te==4 else v['ode']; b.plot(v['t'],100*(np.array(y)-1),mk+('--' if te==4 else '-'),color=c,mfc='w' if te==4 else c,ms=4.5)
    for x,t,n in((a,'(a)','patched solution'),(b,'(b)','with both corrections')): x.axhline(0,color='.4',lw=.8); x.set_xscale('log'); x.set_xticks([.5,1,2,5,10,20,50],['0.5','1','2','5','10','20','50']); x.minorticks_off(); x.set_xlabel(old.L('t','ns')); x.set_ylim(-3,21); x.set_title(n); tag(x,t,.9,.97)
    a.set_ylabel(r'error of $m_s$ [%]'); b.legend(*a.get_legend_handles_labels(),loc='upper center',title='Test',fontsize=7,bbox_to_anchor=(.55,.98)); f.tight_layout(w_pad=1); save(f,'fig_six')
fig_teq(); fig_comb(); fig_six()
