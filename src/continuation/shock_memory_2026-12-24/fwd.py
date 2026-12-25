import sys; sys.path[:0]=['/home/claude/w/thy','/home/claude/w/mem']
import numpy as np, os; _d=os.getcwd(); os.chdir('/home/claude/w/thy'); from pist2 import Q_; os.chdir('/home/claude/w/mem')
from scipy.integrate import cumulative_trapezoid as ct
def shockm(p,g,ts,t0=2e-3,dlm=.004,res=1.5e-3):
    """shock mass for any single-signed drive; mesh end from the momentum law"""
    ts=np.ascontiguousarray(ts,float); lt=np.linspace(np.log(t0*.9),np.log(ts[-1]*1.01),8000); q=np.exp(lt); P=np.asarray(p(q),float); I=ct(P,q,initial=0)+P[0]*q[0]; J=ct(I,q,initial=0)+.5*P[0]*q[0]**2; ms=np.sqrt((g+1)*J); m0=np.sqrt((g+1)/2*P[0])*t0*2e-2; m1=ms[-1]*1.6
    mn=np.r_[0,m0*np.exp(np.arange(0,np.log(m1/m0),dlm))]; out=np.zeros((ts.size,4)); st=Q_.run(mn.size-1,mn,g,lt.size,lt,np.log(P),t0,res,ts.size,ts,out); assert st==0; return out[:,1]
