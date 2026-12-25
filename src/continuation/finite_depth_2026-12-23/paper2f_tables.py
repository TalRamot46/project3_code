"""Tables of the finite-optical-depth paper, from stored runs. Prints LaTeX rows."""
import sys; sys.path.insert(0,'/home/claude/w/uni')
from p2lib import *
G=np.array([1,1.5,2,3,4,5,7,10,13,20,27]); R={}
def f1(x): return '$%.1f$'%x if x<0 else '%.1f'%x
for m in('Au','Cu','Al'):
    c=curves(m); X=np.exp(np.interp(np.log(G),np.log(c['L']),np.log(c['t']))); R[m]=[smooth(c['t'],c[k],X)*100 for k in('phi','front','lag')]; R[m]=[np.where(G<=c['L'][-1]*1.02,r,np.nan) for r in R[m]]
law=''
for i,g in enumerate(G):
    row=['%g'%g]
    for m in('Au','Cu','Al'):
        for j in range(3):
            v=R[m][j][i]; bad=not np.isfinite(v) or (j==0 and ((m!='Au' and g>7) or g>20)); row.append('' if bad else ('$%.1f$'%v if v<-.05 else '%.1f'%abs(v)))
    law+=' & '.join(row)+'\\\\\n'
prof=''; fn=U+'runs/ex3_Al_0.0004_2.78_1.44141.npz'; e=np.load(fn); y=e['xi']/float(e['mh'])
for v in(1.,.99,.95,.9,.8,.6,.4,.2,.1,.05,.02,.01):
    h=lambda k:float(np.interp(np.log(v),np.log(y[::-1]),e[k][::-1])); prof+='%g & %.4f & %.4f & %.4f & %.*f\\\\\n'%(v,h('T'),h('Tr'),h('P')*1e6,max(0,3-int(np.floor(np.log10(h('V'))))),h('V'))
mg='Material & $R$ & 1 ns & 5 ns & 20 ns\\\\\n\\hline\\noalign{\\vskip 1.5pt}\n'
L={'Cu':C['Cu'],'Al':C['Al']}
for m in('Cu','Al'):
    d=np.load(U+f'runs/mg_{m}_d0.015.npz'); t=d['t']
    for k,r in(('None','1'),('0.2','1.5'),('0.02','5'),('0.002','15')):
        X=np.array([1,5,20.]); X=X[X<=t[-1]]; l=smooth(t,1-d[k][:,2]/d['1T'][:,2],X,.15)*L[m][0]*X**L[m][1]; mg+=(m if r=='1' else '')+f' & {r} & '+' & '.join('%.2f'%q for q in l)+'\\\\\n'
print(law); print(prof); print(mg)
if len(sys.argv)>1:
    p=sys.argv[1]; s=open(p).read()
    for a,b in(('LAWROWS\\end',law+'\\end'),('PROFROWS\\end',prof+'\\end'),('MGROWS\\hline',mg+'\\hline')): assert a in s,a; s=s.replace(a,b)
    open(p,'w').write(s)
