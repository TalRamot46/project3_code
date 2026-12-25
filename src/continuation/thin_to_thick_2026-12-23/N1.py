from two import *
from p2lib import curves,smooth
def R1(L,Th,bath): X=(L['cp']-L['hcp'])/L['eta']; C=L['hPf']*L['hs'][2]/L['Pf']; return C*Th**-X*(bath+Th/(2*L['S0']))**L['sp']
if __name__=='__main__':
    for m in('Au','Cu','Al'):
        L=lims(m); eta,c=L['eta'],L['cp']; D=L['depth']
        for b,bn in((1.,''),(1.0656,'_milne')):
            z=curves(m,bn); T=np.geomspace(1e-3,30,60000); r=R1(L,T/D,b); X=T**(1/eta); i=np.where((T>.5)&(r>1))[0][0]; W=X**(c+1); cum=np.cumsum((1-r)*W*np.gradient(np.log(X)))
            sim=lambda k:np.interp(k*z['t1'],z['t'],z['I0']-z['I'])/(np.interp(z['t1'],z['t'],z['p0'])*z['t1']); im=np.argmin(np.where(T<3,r,9))
            print(m,bn or 'marshak','min p/peq %.4f at %.2f; crossing T %.2f; N(theory) %.3f'%(r[im],T[im],T[i],cum[i]),'| sim N at crossing %.3f, 30t1 %.3f, 100t1 %.3f, 200t1 %.3f'%(sim(X[i]),sim(30),sim(100),sim(200)))
