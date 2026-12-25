"""Nova aluminum shock breakout (R. E. Olson 1995, shown in the HELIOS benchmark of Prism, Fig. 2). Read from the vector graphics of the PDF.
t = (x-171.9)/295.68*2.5 ns ; position = (y-420.93)/1.191 um"""
import numpy as np
C=np.array([float(v) for s in "212.04,435.87 216.27,438.18 222.63,442.68 228.63,447.15 235.68,450.69 243.96,456.39 251.04,460.59 257.55,464.82 264.06,468.90 273.57,473.91 285.39,480.45 294.90,485.61 299.52,488.85 305.49,492.12 312.57,497.28".split() for v in s.split(',')]).reshape(-1,2)
T=np.array([[265.74,463.02],[287.76,479.16],[305.94,494.28],[322.08,502.44],[336.66,511.5],[354.96,523.62],[375.06,536.76],[396.12,547.8]]); T[:,1]-=2.52   # centre of the triangle
f=lambda A:np.c_[(A[:,0]-171.9)/295.68*2.5,(A[:,1]-420.93)/1.191]
C,T=f(C),f(T)
if __name__=='__main__': print('circles\n',np.round(C,3).tolist()); print('triangles\n',np.round(T,3).tolist())
