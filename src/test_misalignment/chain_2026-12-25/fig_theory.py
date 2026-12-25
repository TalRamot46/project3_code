"""Fig. of App. H: from t/t_eq to the lag of the shock and the density error, without input from the simulations.
(a) deficit of the front pressure, read from pairs of runs, (b) lag caused by the equilibration, (c) density error of the shocked matter at 2 ns."""
import sys; sys.path.insert(0,'/home/claude/w'); from chain import *
import warnings; warnings.filterwarnings('ignore'); import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, paper_style as ps; from matplotlib.lines import Line2D
R_=pickle.load(open('/home/claude/w/phi_runs.pkl','rb')); N=pickle.load(open('/home/claude/w/dens_runs.pkl','rb')); F=Fcl(.20,4.); T_=(1,2,3,5,6)
if __name__=='__main__':
    with plt.rc_context(dict(ps.RC,**{'axes.grid':False,'lines.linewidth':1.3})):
        fig,(a,b,c)=plt.subplots(1,3,figsize=(7.,2.75)); x=np.geomspace(.25,60,200)
        a.plot(x,100*F(x),color='black',lw=1.3)
        for i,m in((1,None),(5,None),(6,None)):
            s=pv.Solution(i);g=run(s,s.G(.05),x0=.005);a.plot(x,[100*g(y)[0] for y in x],color=pv.COL[i],lw=.9,ls=(0,(4,1.6)),zorder=1)
        for i in T_:
            r=R_[i];k=(r['x']<55)&(r['x']>(.9 if i==1 else .25)); a.plot(r['x'][k],100*r['phi'][k],pv.MARK[i],ms=3.6,color=pv.COL[i],mec='white',mew=.4,zorder=5)
        a.set_xscale('log');a.set_xlim(.25,60);a.set_ylim(-1.5,27);a.set_xlabel(r'$t/t_{\mathrm{eq}}$');a.set_ylabel('deficit of the front pressure (%)')
        for i in T_:
            s=pv.Solution(i);hi={1:20.,2:20.,3:2.,5:50.,6:50.}[i];lo={1:.05,2:.1,3:.05,5:.1,6:.2}[i];t=np.geomspace(lo,hi,30);b.plot(t,[100*lag(s,F,q) for q in t],color=pv.COL[i])
            tt=np.geomspace(lo*1.2,hi*.97,7);l1=series_lag(i,'chi1000',tt);l2=series_lag(i,'2T',tt);b.plot(tt,100*(1-(1-l2)/(1-l1)),pv.MARK[i],ms=3.8,color=pv.COL[i],mec='white',mew=.4,zorder=5)
        b.set_xscale('log');b.set_yscale('log');b.set_ylim(.08,17);b.set_xlabel('time (ns)');b.set_ylabel('shock lag, equilibration (%)')
        for z in(b.xaxis,b.yaxis,a.xaxis): z.set_major_formatter(plt.FuncFormatter(lambda v,_:'%g'%v))
        for i in(3,6,5,1):
            s=pv.Solution(i);X,Y=N[(i,2.)];k=X<(.87 if i==6 else .9);X,Y=X[k],Y[k];c.plot(X,Y,color=pv.COL[i],lw=1.3);z=np.geomspace(max(X.min(),.012),.9,50);c.plot(z,100*dens(s,F,z,2.),color='black',lw=1.1,ls=(0,(1,1.4)),zorder=6)
        c.set_xscale('log');c.set_xlim(.01,1);c.set_ylim(0,25);c.xaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:'%g'%v));c.set_xlabel(r'$m/m_s$ at $2$ ns');c.set_ylabel('density error (%)')
        for ax,l in((a,'a'),(b,'b'),(c,'c')): ax.text(-.005,1.03,'(%s)'%l,transform=ax.transAxes,fontsize=ps.LETTER_SIZE)
        fig.legend([Line2D([],[],color=pv.COL[i],marker=pv.MARK[i],ms=5,mec='white',mew=.5) for i in T_],['Test %d'%i for i in T_],loc='upper center',ncol=5,fontsize=8.5,frameon=False,bbox_to_anchor=(.5,1.015),columnspacing=1.8)
        fig.subplots_adjust(left=.07,right=.99,bottom=.165,top=.85,wspace=.33);fig.savefig('/home/claude/w/response_theory.pdf');fig.savefig('/home/claude/w/response_theory.png',dpi=170)
