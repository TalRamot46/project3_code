from eig2 import *; from star2 import cstar; from deaf import z0; import json
nx={1.25:-.7873,1.4:-.7621,5/3:-.7373}
r=''
for g,l in((1.25,'5/4'),(1.4,'7/5'),(5/3,'5/3')):
    cs=cstar(g); print(g,'%.4f'%cs,nx[g]); row='$%s$ & $%.3f$ & $%.3f$'%(l,cs,nx[g])
    for c in(0.,-.2,-.45,-.6): k,z=K(c,g),z0(c,g)[0]; row+=' & %.2f & %.2f'%(k,z)
    r+=row+'\\\\\n'
open('tab1.tex','w').write(r); print(r)
import sys; sys.path[:0]=['/home/claude/w/exp']; from rth3 import MAT; from taulim import ex
t=''
for m,nm in(('Au','gold'),('Cu','copper'),('Al','aluminum'),('Be','beryllium'),('Pb','lead')):
    M=MAT[m]; g=1+M['r']; cs=cstar(g); a0=ex(M,0.); sl=ex(M,1.)-a0; t+='%s & %.2f & $%.3f$ & $%.2f$ & %.2f & %.2f & $%.2f$\\\\\n'%(nm,g,a0,sl,K(a0,g),z0(a0,g)[0],(cs-a0)/sl)
open('tab2.tex','w').write(t); print(t)
