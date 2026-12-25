from fo import *
if __name__=='__main__':
    te=sys.argv[1]; YM=[float(x) for x in sys.argv[2].split(",")]; b,f=fpc(te,ymin=min(YM)); am=-f.c; aup=(f.ap+b.omega)/(2-b.omega); sh=aup-f.au; j=am*f.xif; out=dict(test=te,gamma=sh,a_up=aup,Pf=f.Pf,xif=f.xif,g=[],J={})
    for ym in YM:
        out['g'].append([ym,*f.first(sh,1.0,0.0,1e-12,ym)]); print(te,'g',out['g'][-1],flush=True)
    for r2 in ((None,.8,2.1) if te in('test1','test4') else (None,)):
        G=1+r2 if r2 else b.gamma_gas; kap=(1+1/r2)/(1+1/f.r) if r2 else 1.0; q=qJ(b,G,am,sh); rr=[]
        for ym in YM:
            p,d=f.first(-q,0.0,kap,1e-12,ym); rr.append([ym,p/j**2,d*f.Pf/j**2]); print(te,'J',r2,q,rr[-1],flush=True)
        out['J'][str(r2)]=dict(q=q,kap=kap,R=rr)
    json.dump(out,open(f'/home/claude/w/fo_{te}.json','w'))
