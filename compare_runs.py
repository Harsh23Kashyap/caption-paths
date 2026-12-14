import hashlib,json
from pathlib import Path
import numpy as np
root=Path('results');rows=[]
for model in ['base','aligned']:
 for kind,limit in [('vectors',1e-7),('geometry',1e-6)]:
  a=np.load(root/'first'/f'{model}-{kind}.npz');b=np.load(root/'fresh'/f'{model}-{kind}.npz');assert a.files==b.files
  for key in a.files:
   delta=float(np.max(np.abs(a[key].astype(float)-b[key].astype(float))));assert delta<=limit
   rows.append({'model':model,'file':kind,'array':key,'max_absolute_difference':delta,'limit':limit})
for name in ['evaluated.json','summary.json','base-metadata.json','aligned-metadata.json']:
 a=(root/'first'/name).read_bytes();b=(root/'fresh'/name).read_bytes();assert a==b,name;rows.append({'file':name,'first_equals_fresh_bytes':True,'sha256':hashlib.sha256(a).hexdigest()})
for name,sha in json.loads(Path('FREEZE.json').read_text()).items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha,name
c=json.loads(Path('cohort.json').read_text());canonical=c['candidate_text_ids'];ev=json.loads((root/'first/evaluated.json').read_text());checked=0
for model,qs in ev.items():
 for q in qs:
  event={canonical[x['index']] for x in q['methods']['events']['path']}
  for control in ['grid50','grid500']:
   assert {canonical[x['index']] for x in q['methods'][control]['path']}<=event;checked+=1
(root/'reproduction-proof.json').write_text(json.dumps({'frozen_inputs_unchanged':True,'arrays':rows,'grid_paths_subset_of_event_paths':checked,'subset_property_is_not_a_semantic_gain':True},indent=2)+'\n');print('Unchanged fresh run verified; all vector/geometry maxima0;',checked,'path inclusions checked')
