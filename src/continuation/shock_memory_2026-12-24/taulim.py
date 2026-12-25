import sys; sys.path[:0]=['/home/claude/w/exp']
from star2 import cstar; from rth3 import MAT
from deaf import z0
def ex(M,tau): a,b,l,m=M['al'],M['b'],M['lam'],M['mu']; cv=(1-tau*(4+a-2*b))/(2+l-2*m); return b*tau-(1-m)*cv
for m,gs in(('Au',.25),('Cu',.4),('Al',.3),('Al',.86),('Be',.5529),('Pb',.3442)):
    M=MAT[m]; g=1+gs; cs=cstar(g); a0=ex(M,0.); sl=ex(M,1.)-a0; print('%s gamma(shocked) %.3f  c_p(tau)=%.4f%+.4f tau ; c*=%.4f -> tau > %.4f | constant T: z0=%.3f'%(m,g,a0,sl,cs,(cs-a0)/sl,z0(a0,g)[0]))
