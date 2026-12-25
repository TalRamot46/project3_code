from sixb import *; import sixb
src=open('/home/claude/w/cross/sixb.py').read()
from bench6 import rows
for cr in(.7,1.,1.4):
    ns={}; exec(src.rsplit("if __name__=='__main__'",1)[0].replace("np.sqrt(B(f)*P)>0","%g*np.sqrt(B(f)*P)>0"%cr),ns); out=[]
    for i in(1,5,6):
        r=rows(i); ts=r[:,0]; x,t0=ns['solve'](i,True,ts); xp,_=ns['solve'](i,False,ts,kin=False); out.append((i,'start %.2g'%t0,np.round((r[:,3]*x/xp)[[0,-1]],4)))
    print(cr,out)
