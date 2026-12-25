"""Sec. V C of the main paper: how much of the transport-diffusion lag does the factor 0.7104/(2/3) remove? From the similarity families alone."""
import sys; sys.path[:0]=['/home/claude/w/cross','/home/claude/w/eq']
from sixb import *; import sixb as SB, inspect
g0=SB.get; print(inspect.signature(g0))
def lag(i,ts,**k):
    SB.fields.cache_clear(); SB.get=lambda m,tau=0.,**q:g0(m,tau,**k); x,_=SB.solve(i,True,ts); SB.get=g0; SB.fields.cache_clear(); y,_=SB.solve(i,False,ts); return 100*(1-x/y)
for i,T in((1,(2.,)),(5,(2.,50.)),(6,(2.,50.))):
    T=np.array(T); a=lag(i,T,mode='_2T'); 
    try: b=lag(i,T); c=lag(i,T,bath=1.0656)
    except Exception as e: print(i,repr(e)); continue
    print('Test',i,T,'2T',np.round(a,2),'TR',np.round(b,2),'TR Milne',np.round(c,2),'| transport part',np.round(b-a,2),'removed by 1.066:',np.round((b-c)/(b-a),2))
