import numpy as np, json
S=json.load(open('stored.json')); ref={v[0]:(v[1],1-v[1]/S['cu_chi1000'][i][1],v[2]/S['cu_chi1000'][i][2]) for i,v in enumerate(S['cu_sn8'])}
a=np.load('runs/indep_cu_cold_sn8_T2_scaled.npz'); b=np.load('runs/indep_cu_cold_chi1000_T2_scaled.npz'); 
f=lambda d,t,j:np.exp(np.polyval(np.polyfit(np.log(d['t'][z]/t),np.log(d['fr'][z,j]),1),0)) if (z:=(abs(np.log(d['t']/t))<.08)&np.isfinite(d['fr'][:,j])).sum()>2 else np.nan
for T in(.5,1,2,4.9):
    t=T*.3499e-9; ms,m1=f(a,t,1),f(b,t,1); mh,h1=f(a,t,0),f(b,t,0); r=ref.get(T if T<4 else 5); print('image of %.1f ns: 200 eV lag %.4f front ratio %.4f | 100 eV lag %.4f front %.4f | mass / scaled mass of the 100 eV S8 run %.4f'%(T,1-ms/m1,mh/h1,r[1],r[2],ms/(r[0]*2.7992*(T/(T if T<4 else 5))**.786)))
