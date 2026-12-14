import numpy as np
from analyze import event_search,sampled

def ids(path):return[x['index'] for x in path]
# A two-point grid misses a real intermediate winner.
s=np.array([.2,.5,.4]);r=np.array([.1,.9,.5]);canonical=[0,1,2]
assert ids(event_search(s,r,canonical)[0])==[0,2,1]
assert ids(sampled(s,r,2,canonical)[0])==[0,1]
# Simultaneous activation must be resolved after the whole radius group.
assert ids(event_search(np.array([.9,.8,.7]),np.array([.4,.4,.2]),canonical)[0])==[2,0]
# Earlier original index wins a later-activated exact score tie.
assert ids(event_search(np.array([.9,.9,.1]),np.array([.3,.2,.1]),canonical)[0])==[2,1,0]
# Different candidate positions with identical canonical text collapse adjacently.
assert ids(event_search(np.array([.2,.2,.7]),np.array([.1,.1,.3]),[0,0,1])[0])==[0,2]
print('Independent expected-path fixtures pass: missed middle, grouped activation, index tie, canonical duplicate')
