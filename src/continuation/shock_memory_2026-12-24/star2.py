from eig2 import *
from eig2 import _f
@nb.njit(cache=True)
def H(c,g,w,n=20000,x1=-20.):
    """min over m of (C^2/(delta m)^2 -1), C Lagrangian sound speed: >0 -> subsonic everywhere; returns also P at end and flag"""
    d=(2+c)/(2+w); y=np.zeros(7,np.complex128); y[0]=(g-1)/(g+1);y[1]=2/(g+1)*d;y[2]=2/(g+1)*d*d; h=x1/n; mn=1e9; xm=0.
    for i in range(n):
        x=i*h; k1=_f(x,y,c,g,w,d,0j,0j);k2=_f(x+h/2,y+h/2*k1,c,g,w,d,0j,0j);k3=_f(x+h/2,y+h/2*k2,c,g,w,d,0j,0j);k4=_f(x+h,y+h*k3,c,g,w,d,0j,0j); y=y+h/6*(k1+2*k2+2*k3+k4)
        q=(g*y[2]/y[0]).real/(d*np.exp(x+h))**2-1
        if not (q>0): return -1.,x,0.
        if q<mn: mn=q; xm=x
    return mn,xm,y[2].real
def cstar(g,w=0.,lo=-.995,hi=-.5):
    for _ in range(45):
        c=(lo+hi)/2
        if H(c,g,w)[0]<=0: lo=c
        else: hi=c
    return hi
if __name__=='__main__':
    for g in(1.05,1.1,1.2,1.25,1.4,5/3,2.,3.):
        c=cstar(g); mn,xm,P=H(c+1e-9,g,0.); print('g %.4f c* %.6f  alpha* %.6f  min sonic %.2e at m/ms %.4f  P0/Ps at c* %.5f'%(g,c,1+c/2,mn,np.exp(xm),P/(2/(g+1)*(1+c/2)**2)),flush=True)
        for e in(.1,.05,.02,.01,.004,.001,.0003): 
            f=lambda s:F(s,c+e,g); ss=-np.geomspace(.002,.9,60); v=[f(s) for s in ss]; z=[brentq(f,ss[i],ss[i+1]) for i in range(59) if v[i]*v[i+1]<0]; print('    c-c* %.4f  1+c %.4f eig'%(e,1+c+e),np.round(z,5),flush=True)
