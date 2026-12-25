"""theory family against stored transport runs"""
from two import *; from p2lib import curves,smooth; import glob,sys
def eqmf(L,th=.3):
    o=L['eo']; t=Tf(L['M'],o[:,4],np.exp(o[:,2])); x=1-np.exp(o[:,0]); k=np.argmax(t>th*1.2); return np.interp(th,t[:k+1],x[:k+1])
if __name__=='__main__':
    for m in('Au','Cu','Al'):
        for b,bn in((1.,''),(1.0656,'_milne')):
            try: D=pickle.load(open(f'fam2_{m}_{b:g}.pkl','rb'))
            except Exception: continue
            L=lims(m); c=curves(m,bn); q=eqmf(L); h=D['H'][-1]; h2=D['H'][-2] if len(D['H'])>1 else h; X=np.exp(np.interp(np.log(h[:,1]),np.log(c['L']),np.log(c['t']))); ok=(h[:,1]>c['L'][0]*1.15)&(h[:,1]<c['L'][-1]*.95)
            print(m,bn or 'marshak','passes',len(D['H'])); print('  T  ',np.round(h[ok,1],2)); print('  phi thy',np.round((1-.5*(h+h2)[ok,4])*100,2)); print('  phi sim',np.round(smooth(c['t'],c['phi'],X,.15)[ok]*100,2)); print('  df  thy',np.round((1-.5*(h+h2)[ok,3]/q)*100,2)); print('  df  sim',np.round(smooth(c['t'],c['front'],X,.1)[ok]*100,2))
