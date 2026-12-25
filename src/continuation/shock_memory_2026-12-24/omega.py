from eig2 import *; from star2 import cstar; from deaf import z0
print('density x^-om, w=om/(1-om): check exact points s=0 -> 1/(2+w), s=-1 -> delta/c, pole at -(1+c)')
for om in(-.5,0.,.5):
    w=om/(1-om)
    for g in(1.25,1.4):
        cs=cstar(g,w); c=-.3; d=(2+c)/(2+w); s=-(1+c)
        print('om %.1f g %.2f c* %.4f | R(0) %.4f exact %.4f ; R(-1) %.4f exact %.4f ; F(-(1+c)) %.1e ; K(-.3) %.4f slab %.4f ; z0 %.3f'%(om,g,cs,R(1e-9,c,g,w),1/(2+w),R(-1.,c,g,w),d/c,F(s,c,g,w),K(c,g,w),(2+c)/(2+w)*1.,z0(c,g,w)[0]))
