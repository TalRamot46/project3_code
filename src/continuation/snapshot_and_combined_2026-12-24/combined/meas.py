"""combined term, measured: lag, pressure deficit and front deficit of transport vs one temperature, at 100 x solid density (eps -> 0) and at solid density"""
import sys; sys.path[:0]=['/home/claude/w/uni']; from p2lib import *; import sys
def cur(m,r,ph,d='0.01'):
    A=load(f'{m}_r{r}_{ph}_d{d}_T1_k1.npz'); B=load(f'{m}_r{r}_1T_d{d}_T1_k1.npz'); t=A[:,0]; L1,q=C[m]; return t,L1*t**q,A,B
if __name__=='__main__':
    for m in('Au','Cu','Al'):
        for ph,d in(('TR','0.01'),('2T','0.02')):
            R={r:cur(m,r,ph,d) for r in(1,100)}; T=R[1][1]; G=np.array([1.5,2,2.5,3,4,5,7,10,14,20]); G=G[(G<T[-1]*.95)&(G>T[10])]; X=(G/C[m][0])**(1/C[m][1]); f=lambda r,k,w=.13:smooth(R[r][0],1-R[r][2][:,k]/R[r][3][:,k],X,w)
            eps=smooth(R[1][0],R[1][3][:,1]/R[1][3][:,2],X); print(m,ph,'t[ns]',np.round(X,3)); print('   depth ',G); print('   eps   ',np.round(eps,3))
            for n,k in(('lag m_s',2),('p deficit',3),('m_f deficit',1)): a,b=f(100,k),f(1,k); print('   %-11s dense %s | solid %s | (dense-solid)/(eps*lag) %s'%(n,np.round(100*a,2),np.round(100*b,2),np.round((a-b)/(eps*f(100,2)),2)))
