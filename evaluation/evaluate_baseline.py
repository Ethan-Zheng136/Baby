import numpy as np

def axisangle(q):
 q=q.copy();q[3]=np.clip(q[3],-1.,1.);den=np.sqrt(1.-q[3]*q[3])
 return np.zeros(3) if np.isclose(den,0.) else q[:3]*2.*np.arccos(q[3])/den
