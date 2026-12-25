import warnings; warnings.filterwarnings('ignore')
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('attack.py').read().split("print('1)")[0])
f=1.115; tot=[];base=[];cst=[]
print('drive BEFORE the first recorded velocity (reconstruction x 1.115 against Dante)')
for n in N:
    t,me,s,t0=med(n); tt,D=get(n); k=heard[n]&(t<tt[0]); dd=dante(n,t)[k]; e=np.log(me[k]*f/dd); tot.append(e)
    # baseline: constant drive that gives the measured transit (mean velocity since launch)
    from scipy.optimize import brentq
    def tb(T): x,a,mf,st=fwd(np.r_[t0,t0+.1,60.],np.r_[1.,T2p(T),T2p(T)],tmax=30.); return np.interp(192.,x,a)-tend(n)
    Tc=brentq(tb,50,140,xtol=.2); c=np.log(Tc/dd); cst.append(c); w=np.where(k)[0][::3]
    print(' %-6s record starts %.1f ns; window %.1f-%.1f ns: rms %.1f%% | Dante %s -> shock %s | constant drive %.0f eV'%(n,tt[0],t[k][0],t[k][-1],100*np.sqrt(np.mean(e**2)),np.round(dante(n,t)[w]),np.round(me[w]*f),Tc*f))
print(' all: reconstruction rms %.1f%%'%(100*np.sqrt(np.mean([np.mean(e**2) for e in tot]))),'| best constant drive per shot (own mean velocity, best common factor) rms %.1f%%'%rms(cst)[1],'| reconstruction with its best common factor %.1f%%'%rms(tot)[1])
# the late rise which the shock did not hear
P2="472:479 488:467 504:501 512:490 520:449 528:419 536:416 544:410 552:391 560:337 568:310 576:288 584:281 608:260 616:261 624:271 632:278 640:287 648:287 656:311"; B2="472:498 480:504 488:476 496:467 504:447 512:427 520:406 528:372 536:341 544:316 552:301 560:287 568:272 576:265 584:261 600:280 608:280 616:288 624:300"
for n,q in(('ASLF1',P2),('ASLF2',B2)):
    a=np.array([[float(v) for v in z.split(':')] for z in q.split()]); tx=(a[:,0]-20)/62.2; Tx=50+(778-a[:,1])/6.236; tt,D=get(n); g=[8.,8.5,9.,9.5,9.9]; print(n,'late rise: t',g,'Dante',np.round(np.interp(g,tx,Tx)),'velocity of the first shock',np.round(np.interp(g,tt,D),1),'naive T x1.077',np.round(1.077*naive(n,np.array(g))))
