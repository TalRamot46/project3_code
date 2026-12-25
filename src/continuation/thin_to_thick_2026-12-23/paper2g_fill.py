"""Fill the tables of the thin-to-thick paper from the ODE theory (no hand-typed numbers)."""
import sys,json; sys.path[:0]=['/home/claude/w/thy','/home/claude/w/uni','/home/claude/w/fd/scripts']; import os; os.chdir('/home/claude/w/thy')
from p2theory import *; from paper1_figs import C; import p2lib as q
P='/home/claude/w/fd/paper2_finite_optical_depth/'; NM=dict(Au='gold',Cu='copper',Al='aluminum',Be='beryllium',Pb='lead'); t=''
s3=lambda v:('%.0f'%v if v>=99.5 else '%.1f'%v if v>=9.95 else '%.2f'%v)
for m in('Au','Cu','Al','Be','Pb'):
    L=get(m); u=natural(L['M']); D=L['depth']; t1=u['t']*D**(-1/L['eta'])*1e3; T1=(1e3/t1)**L['eta']; t+=f"{NM[m]} & ${L['cp']:.3f}$ & {L['eta']:.3f} & {T1:.2f} & {s3(t1) if t1<999 else '%d'%(round(t1,-1))} & {D:.3f} & {L['S0']:.3f} & {L['x']:.3f} & {L['s']:.3f} & {L['C']:.3f} & {L['Tm']:.2f} & {L['phim']:.3f} & {L['Th']:.2f} & {L['Tha']:.2f}\\\\\n"
G=np.array([.2,.5,1,1.5,2,3,4,5,7,10,15]); f1=lambda v:('$%.1f$'%v if v<-.05 else '%.1f'%abs(v)); law=''
R={m:(get(m)['fam'](G/get(m)['depth'])*100,np.interp(G,get(m)['T'],get(m)['dm'])*100,pist(get(m),get(m)['fam'],G,t0=1e-5)*100) for m in NM}
for i,g in enumerate(G): law+='%g & '%g+' & '.join(' & '.join(f1(R[m][j][i]) for j in range(3)) for m in NM)+'\\\\\n'
S=json.load(open(q.U+'stored.json')); tt=''; mx={}
for i in(0,1,2,3,4,6):
    row=['%g'%S['cu_sn8'][i][0]]
    for m,te,s in(('Cu','test5','cu'),('Al','test6','al')):
        ti,_,ms=0,0,0; v=S[s+'_sn8'][i]; k=[x for x in C if x['test']==te and x['r2'] is None and x['t']==v[0]][0]; L=get(m); l=mom(L,L['cl'],[q.C[m][0]*v[0]**q.C[m][1]])[0]; w=(k['pat']/v[1],k['full']/v[1],k['full']*(1-l)/v[1]); row+=['%.3f'%a for a in w]; mx[m]=max(mx.get(m,0),abs(w[2]-1))
    tt+=' & '.join(row)+'\\\\\n'
print(t); print(law); print(tt,mx)
if __name__=='__main__' and len(sys.argv)>1:
    s=open(P+'template.tex').read(); kv=dict(TABTHEORY=t,TABLAW=law,TABTARGETS=tt); kv.update(json.load(open('/home/claude/w/thy/text_numbers.json')))
    for k,v in kv.items(): assert k in s,k; s=s.replace(k,v)
    open(P+'finite_optical_depth.tex','w').write(s)
