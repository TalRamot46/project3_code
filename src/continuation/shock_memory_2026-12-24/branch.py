from eig2 import *; from star2 import cstar; import pickle
out={}
for g in(1.4,1.25):
    cs=cstar(g); C=[];S=[]
    for c in np.r_[cs+np.geomspace(3e-4,.02,6),np.linspace(cs+.03,-.3,16)]:
        lim=-(2+c+c/g)+.02; ss=np.linspace(max(lim,-3.2),-1e-3,60); f=np.array([F(s,c,g)*(s+1+c)**0 for s in ss]); 
        # divide out the known zero at -(1+c)
        h=f/(ss+1+c); z=[brentq(lambda s:F(s,c,g)/(s+1+c),ss[i],ss[i+1]) for i in range(59) if h[i]*h[i+1]<0 and abs(h[i])<1e3]
        z=[q for q in z if abs(q+1+c)>1e-6]
        if z: C.append(c); S.append(max(z))
    out[g]=(cs,np.array(C),np.array(S)); print(g,cs,np.round(np.c_[C,S],4).tolist(),flush=True)
pickle.dump(out,open('branch.pkl','wb'))
