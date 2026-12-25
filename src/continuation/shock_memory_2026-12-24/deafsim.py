"""Nonlinear check of the deaf window: raise the drive by 10% at t1=1; when does the shock hear it?"""
import sys; sys.path[:0]=['/home/claude/w/thy']
import os; os.chdir('/home/claude/w/thy'); from pist2 import shock; os.chdir('/home/claude/w/mem')
import numpy as np; from deaf import z0
for g,c in((1.4,0.),(1.25,-.45),(1.4,-.4)):
    ts=np.exp(np.linspace(np.log(.7),np.log(40),60)); f=lambda t:t**c; h=lambda t:t**c*(1+.1*.5*(1+np.tanh(np.log(t)/.03)))
    a=shock(f,g,c,ts,t0=1e-2,dlm=.004,res=1.6e-3); b=shock(h,g,c,ts,t0=1e-2,dlm=.004,res=1.6e-3); r=np.log(b/a); D=1+c/2+0*ts
    dm=np.gradient(r,np.log(ts)); dD=r+dm/(1+c/2); ps=2*dD/np.log(1.1)        # ln p_s response normalised
    z,_=z0(c,g); print('g %.2f c %.2f predicted first sound at t/t1 = %.2f ; first echo-weighted response'%(g,c,1/z)); print('  t/t1',np.round(ts[::4],2)); print('  resp',np.round(ps[::4],3),flush=True)
