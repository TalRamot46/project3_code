from eig2 import *
from deaf import z0
import sys,pickle
def step(c,g,x,wd=.06,om=80.,dw=.06,sr=.3,nn=9000):
    """response of ln p_s (=2 dD/D) at ln(t/t1)=x to a (log-smoothed) step in ln p0 switched on at t1"""
    d=1+c/2; w=np.arange(0,om,dw); s=sr+1j*w
    H=np.array([ (d+z)/d*2*R(z,c,g) if 0 else 2*(d+z)/d/ (lambda y: y[4]/y[2])(run(c,g,z,0.,-16.,nn)[0]) for z in s])*np.exp(s**2*wd**2/2)/s
    return np.array([ (np.trapezoid((H*np.exp(s*a)).real,w))/np.pi for a in x])
if __name__=='__main__':
    out={}
    for g,c in((1.4,0.),(1.25,-.45),(1.3,-.42),(1.4,-.4),(1.25,0.),(1.3,.4),(5/3,-.42),(1.4,-.7)):
        x=np.linspace(-.3,6,316); y=step(c,g,x); out[g,c]=(x,y); z,_=z0(c,g); i=lambda q:float(np.interp(-np.log(q),x,y))
        print('g %.3f c %.2f z0 %.3f -> ln(1/z0) %.3f | response at t/t1 = 1,1.3,1.6,2,2.5,3,4,6,10,30,100,300:'%(g,c,z,-np.log(z)),np.round([i(1/q) for q in(1,1.3,1.6,2,2.5,3,4,6,10,30,100,300)],3),flush=True)
    pickle.dump(out,open('kern.pkl','wb'))
