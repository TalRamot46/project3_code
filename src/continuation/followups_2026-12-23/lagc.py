from tt import *
YR=np.unique(np.concatenate([np.exp(np.linspace(np.log(1.0001e-6),np.log(.5),2500)),1-np.exp(np.linspace(np.log(3e-9),np.log(.5),3000))]))
YM=float(__import__('os').environ.get('YM','1e-3'))
def LL(h,chi,t):
    us=h.u_scale(t); ps=h.p_scale(t); vs=us*us/ps; Ts=h.Tb*t**h.tau; kP=chi/(h.g*Ts**h.alpha*vs**h.lambdap); return CL*AR*Ts**4*kP*t/(ps*vs)
def gL(h): return 1+h.tau*(4-h.alpha-h.beta)-h.c1*(h.lambdap+h.mu)
def mkref(w):
    Y=w.prof(YR); ok=np.isfinite(Y[:,0]); y=YR[ok]; Y=Y[ok]; return dict(xi=w.x,Pf=w.Pf,y=y,u=np.where(y<.5,np.log(2*y),-np.log(2*(1-y))),lV=np.log(Y[:,0]).copy(),U=Y[:,1].copy(),P=Y[:,2].copy(),W=Y[:,4].copy())
def cross(w,ref=None,Tc=.3):
    y=1-np.exp(np.linspace(np.log(2e-7),np.log(.3),4000)); Y=w.prof(np.sort(y)); y=np.sort(y); T=w.theta(Y); ok=np.isfinite(T); return float(np.interp(-Tc,-T[ok],y[ok]))
def table(tau,t,CH,s=1.0,Lref=None,rt=1e-8):
    h=heat_solve(au_heat_kwargs(tau),0.0); Lu=LL(h,1.0,t*1e-9); kw=dict(lamP=h.lambdap,alphaP=h.alpha,rtol=rt); wr=Wave(h,Lu*Lref,**kw).solve(h.xsi_f,h.Pf,tol=1e-7); R=mkref(wr); y3r=cross(wr); out=[]; x,P=R['xi'],R['Pf']; g=gL(h)
    for chi in CH:
        t0=time.time(); 
        try: w=Wave(h,Lu*chi,**kw).setref(R,s*g); w.xm=YM; w.pm=(float(np.exp(np.interp(np.log(YM),np.log(R['y']),np.log(R['P'])))),float(np.interp(np.log(YM),np.log(R['y']),R['W']))); w.solve(x*(1-1e-3),P,tol=1e-7)
        except Exception as e: print('ok fail',tau,chi,e,flush=True); break
        yy=np.array([.03,.1,.2,.3,.5,.7,.85,.95]); y3=cross(w); Yp=w.prof(yy*y3); Yr=wr.prof(yy*y3r); Th=w.theta(Yp); a=np.exp(np.linspace(np.log(1.01*YM),np.log(.999),400)); Ya=w.prof(a); Ta=w.theta(Ya); Lam=4*h.r/h.beta*w.L*Ta**(4-h.alpha)*Ya[:,0]**-h.lambdap/(Ya[:,2]*Ya[:,0]); 
        o=dict(tau=tau,s=s,chi=chi,t=t,L=w.L,Lam50=float(np.interp(.5,a,Lam)),x=w.x/R['xi'],P=w.Pf/R['Pf'],mh=w.x*y3/(R['xi']*y3r),y3=y3,y3r=y3r,p=(Yp[:,2]/Yr[:,2]).tolist(),gap=(1-Th/Yp[:,4]**.25).tolist(),err=w.err); out.append(o); x,P=w.x,w.Pf
        print('ok tau %.3f s %g chi %g L %.4g Lam50 %.3g x %.5f mh %.5f P %.5f p'%(tau,s,chi,w.L,o['Lam50'],o['x'],o['mh'],o['P']),np.round(o['p'],4),'gap',np.round(o['gap'],4),'%.0fs err %.0e'%(time.time()-t0,w.err),flush=True)
    return out
if __name__=='__main__':
    a=sys.argv[1]
    if a=='G': o=table(10/23,.25,[100,30,10,3,1,.5,.3,.2,.1,.05],Lref=1000)
    if a=='T': o=table(0.0,1.0,[float(z) for z in sys.argv[2].split(',')],Lref=float(sys.argv[3]))
    json.dump(o,open(f'lagc_{a}.json','w'))
