"""Fill the tables of the united paper."""
import sys,json; sys.path[:0]=['/home/claude/w/fd/scripts','/home/claude/w/one','/home/claude/w/thy','/home/claude/w/uni']
from paper2g_fill import *; import bench6, pickle; from ex import Ex, MAT as MX
P3='/home/claude/w/fd/paper_united/'; ONE='/home/claude/w/one/'
t=''
for m in('Au','Cu','Al','Be','Pb'):
    L=get(m); u=natural(L['M']); D=L['depth']; t1=u['t']*D**(-1/L['eta'])*1e3; T1=(1e3/t1)**L['eta']; t+=f"{NM[m]} & ${L['cp']:.3f}$ & {L['eta']:.3f} & {(2+L['cp'])/2-L['cm']:.3f} & {2*L['eta']:.3f} & {1+L['cp']:.3f} & {T1:.2f} & {s3(t1) if t1<999 else '%d'%(round(t1,-1))} & {D:.3f} & {L['S0']:.3f} & {L['x']:.3f} & {L['s']:.3f} & {L['C']:.3f} & {L['Tm']:.2f} & {L['phim']:.3f} & {L['Th']:.2f}\\\\\n"
ex='';dev=[]
CASES=[('Al',-.06,'line_Al_dn.pkl','sl_Al_-0.06_d0.005.npz',2.78,4e-4,1.25,'Al'),('Al',0.,'line_Al_up.pkl',None,2.78,4e-4,1.25,'Al'),('Al',.1,'line_Al_up.pkl','sl_Al_0.1_d0.005.npz',2.78,4e-4,1.25,'Al'),('Cu',.1,'line_Cu_up.pkl','sl_Cu_0.1_d0.005.npz',8.96,1.25e-3,1.1067,'Cu')]
prof=''
for m,tau,fn,sf,rho,mref,Tb,nm in CASES:
    D=pickle.load(open(ONE+'line2.pkl','rb'))[m,tau]; r=D['res']; e=D['e']; s=Ex(dict(MX[m]),tau,mref,rho,Tb); st,sl=s.slab(D['xf'],D['xs'],True); x=np.exp(sl[:,0])[::-1]; p=sl[::-1,4]; k=(x>1.05*r['mf'])&(x<1.25*r['mf']); pm=np.trapezoid(p[k],x[k])/(x[k][-1]-x[k][0]) if k.sum()>3 else np.interp(1.15*r['mf'],x,p)
    fp=ONE+sf if sf else q.U+'runs/G_Al_0.0004_2.78_1.44141_transport_d0.005_rt0_deep.npz'
    if not os.path.exists(fp): fp=fp.replace('d0.005','d0.01'); print('COARSE',fp)
    if not os.path.exists(fp): print('MISSING',fp); continue
    o=np.load(fp)['o']; tt=o[:,0]; z=(tt>tt[-1]*.3)&np.isfinite(o[:,1]); f=lambda j,c:float(np.exp(np.mean(np.log(o[z,j]/tt[z]**c)))); sm=(f(1,e['cm']),f(2,e['cm']),f(3,e['cp'])); 
    if tau==0.: # stored run uses T=0.3 heV for the front
        Te=s.T(D['o'][:,4],np.exp(D['o'][:,2])); kk=np.argmax(Te); mf3=np.interp(.3,Te[:kk+1],D['o'][:kk+1,1]); fac=r['mf']/mf3; sm=(sm[0]*fac,sm[1],sm[2])
    dv=[sm[0]/r['mf']-1,sm[1]/r['ms']-1,sm[2]/pm-1]; dev.append(dv); print(m,tau,'ODE',r['mf'],r['ms'],pm,'sim',sm,'dev %',np.round(np.array(dv)*100,2))
    ex+=f"{nm} & ${tau:g}$ & ${e['om']:.3f}$ & {e['n']:.3f} & {r['eps']:.3f} & {r['L']:.2f} & {r['mf']*1e3:.4f} & {r['ms']*1e3:.3f} & {pm*1e6:.2f}\\\\\n"+f" & & & & & & {sm[0]*1e3:.4f} & {sm[1]*1e3:.3f} & {sm[2]*1e6:.2f}\\\\\n"
    if m=='Al' and tau==.1:
        O=D['o']; X=O[::-1,1]*1e3; V=np.exp(O[::-1,2]); U=O[::-1,3]; PP=O[::-1,4]; T=s.T(PP,V); fe=np.interp(np.log(O[::-1,1]/D['xf']),*D['F']); Tr=np.abs(O[::-1,6]/fe)**.25; Xs=x*1e3; Vs=np.exp(sl[::-1,2]); Us=sl[::-1,3]; Ts=s.T(p,Vs); T0=T
        fv=lambda v:('%.1f'%v if v>=99.95 else '%.2f'%v if v>=9.995 else '%.3f'%v if v>=.9995 else '%.4f'%v)
        for a in(.02,.05,.1,.2,.4,.6,.8,.95,1.05,1.1): i=lambda y:float(np.interp(a,X,y)); prof+=f"{a:g} & {i(T):.4f} & {i(Tr):.4f} & {i(PP)*1e6:.3f} & {fv(i(V))} & {'$%.1f$'%(i(U)*1e4)}\\\\\n"
        for a in(1.13,1.5,2.,2.5): i=lambda y:float(np.interp(a,Xs,y)); prof+=f"{a:g} & {i(Ts):.4f} & & {i(p)*1e6:.3f} & {fv(i(Vs))} & {'$%.1f$'%(i(Us)*1e4)}\\\\\n"
six=''
for te in range(1,7):
    r=bench6.rows(te); pick=[0,len(r)-1] if te in(1,2,4) else [0,2,len(r)-1]
    for j,i in enumerate(pick): six+=(str(te) if j==0 else '')+f" & {r[i,0]:g} & {r[i,2]:.3f} & {r[i,1]:.1f} & {r[i,3]:.3f} & {r[i,4]:.3f} & {r[i,5]:.3f}\\\\\n"
print(ex); print(prof); print(six); dev=np.abs(np.array(dev))*100
if len(sys.argv)>1:
    s=open(P3+'template.tex').read(); kv=dict(TABTHEORY=t,TABEXACT=ex,TABPROFILE=prof,TABSIX=six,EXPSIM='1.5'); kv.update(json.load(open('/home/claude/w/thy/text_numbers.json')))
    for k,v in kv.items(): assert k in s,k; s=s.replace(k,v)
    open(P3+'approach_to_self_similarity.tex','w').write(s)
