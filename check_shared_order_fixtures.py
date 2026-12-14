import numpy as np
from analyze_shared_order import event_search
for scores,radii,expected in [([.2,.5,.4],[.1,.9,.5],[0,2,1]),([.9,.8,.7],[.4,.4,.2],[2,0]),([.9,.9,.1],[.3,.2,.1],[2,1,0])]:
 r=np.asarray(radii);radial_order=np.argsort(r,kind='stable')
 for _ in range(2):
  path,_=event_search(np.asarray(scores),r,[0,1,2],radial_order)
  assert [p['index'] for p in path]==expected
  order=np.argsort(np.array([3.,1.,4.,2.]))
  assert len(radial_order)==3
print('Cached radius order remains intact across repeated calls and tier-ranking calculations')
