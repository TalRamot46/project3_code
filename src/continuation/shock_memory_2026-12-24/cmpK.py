from eig2 import *
for g,c in((1.25,-.4375),(1.4,-.4),(5/3,-.42),(1.25,-.2),(1.4,-.7)):
    print('g %.3f c %.3f'%(g,c)); print('   K exact %.4f slab %.4f'%(K(c,g),(2+c)/2))
    for q in(-.5,-.2,-.05,.1,.2,.3,.7,.82,1.,1.2):
        if q<2+c+c/g-.05: print('   q %.2f  R exact %.4f  slab %.4f'%(q,R(-q,c,g),.5*(1+c)*(2+c)/((1+c-q)*(2+c-q))))
