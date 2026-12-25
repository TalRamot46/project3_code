from exact2T import *; import glob
def sim(fn):
    d=np.load(fn); m=d['m']; mc=m-.5*np.diff(m,prepend=0.0); T=d['T']; Ts=1.160451812e6; j=np.where((T>.3*Ts)&(mc<.7*float(d['ms'])))[0][-1]; mh=float(np.interp(-.3*Ts,-T[j:j+2],mc[j:j+2])); return d,mc,mh,float(d['ms'])
if __name__=='__main__':
    out={}
    for L in(1e2,1e3,1e4):
        e=Exact2T(L,.053924).solve2(); y=np.unique(np.concatenate([np.exp(np.linspace(np.log(1.2e-6),np.log(.6),600)),1-np.exp(np.linspace(np.log(1e-7),np.log(.4),1500))])); Y=e.shot2(e.xif,e.lms,gy=y)[2]; T=(Y[:,2]*Y[:,0]**e.f.k)**(1/e.f.beta); ok=np.isfinite(T); y,Y,T=y[ok],Y[ok],T[ok]; a=.25**.515625; mf=e.xif*e.ms*a; ms=float(np.exp(e.lms))*a; k=y>.5; y3=float(np.interp(-.3,-T[k],y[k])); un=e.w.x*e.ms*a
        for fn in sorted(glob.glob('runs2T/PL1e%d_line_G5*'%round(np.log10(L)))):
            d,mc,mh,mss=sim(fn); q=np.array([1e-4,1e-3,.01,.05,.1,.3,.5,.7,.85,.95]); t=.25; ap,av=-43/96,25/48; ps=e.ps*t**ap; vs=e.vs*t**av
            print('ok L %g %s sim/ex ms %.4f mh %.4f'%(L,fn.split('_')[-2],mss/ms,mh/(mf*y3)),'T',np.round(np.interp(q*mf,mc,d['T'])/1.160451812e6/np.interp(q,y,T),3),'Tr',np.round(np.interp(q*mf,mc,d['Tr'])/1.160451812e6/np.interp(q,y,Y[:,4]**.25),3),'p',np.round(np.interp(q*mf,mc,d['p'])/ps/np.interp(q,y,Y[:,2]),4),flush=True)
        out['%g'%L]=dict(y=y.tolist(),V=Y[:,0].tolist(),P=Y[:,2].tolist(),W=Y[:,4].tolist(),T=T.tolist(),mf=mf/a,ms=ms/a,y3=y3,unc_x=e.w.x,unc_P=e.w.Pf,xif=e.xif,lms=float(e.lms),Mscale=e.ms,ps=e.ps,vs=e.vs,us=e.us)
    json.dump(out,open('exact2T.json','w'))
