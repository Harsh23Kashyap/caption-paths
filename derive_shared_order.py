import hashlib,json
from pathlib import Path
src=Path('analyze.py').read_text();assert hashlib.sha256(Path('analyze.py').read_bytes()).hexdigest()==json.loads(Path('FREEZE.json').read_text())['analyze.py']
changes=[("def event_search(scores,radii,canonical):\n order=np.argsort(radii,kind='stable');path=[]", "def event_search(scores,radii,canonical,radial_order):\n order=radial_order;path=[]"),("  for qi,q in enumerate(c['queries']):", "  sort_start=time.perf_counter();radial_order=np.argsort(radii,kind='stable');sort_seconds=time.perf_counter()-sort_start\n  for qi,q in enumerate(c['queries']):"),("event_search(S[qi],radii,canonical) if steps is None", "event_search(S[qi],radii,canonical,radial_order) if steps is None"),("timing.append({'model':model,'retrieval_seconds':elapsed})", "timing.append({'model':model,'shared_sort_seconds':sort_seconds,'retrieval_seconds':elapsed})")]
for before,after in changes:
 assert src.count(before)==1,before;src=src.replace(before,after,1)
p=Path('analyze_shared_order.py')
if p.exists():assert p.read_text()==src,'derived source differs'
else:p.write_text(src)
print('Shared-order analyzer is an exact four-replacement derivation of frozen source')
