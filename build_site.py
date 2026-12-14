import hashlib,json,pathlib
p=pathlib.Path(__file__).parent;out=p/'website'
cohort=json.loads((p/'cohort.json').read_text()); evaluated=json.loads((p/'results/first/evaluated.json').read_text())
for rows in evaluated.values():
 for row in rows:
  for method in row['methods'].values():
   for point in method['path']:point['caption_id']=cohort['candidate_text_ids'][point['index']]
data={'cohort':cohort,'models':evaluated,'summary':json.loads((p/'results/first/summary.json').read_text()),'timing':json.loads((p/'results/shared-order/analysis-timing.json').read_text()),'protocol_commit':'716e42e','source_revision':'c8ddc41cdb0fcdf39f711875c9c72c14bbbbb0dc'}
raw=json.dumps(data,separators=(',',':')).encode();(out/'study.json').write_bytes(raw)
(out/'manifest.json').write_text(json.dumps({'study.json':hashlib.sha256(raw).hexdigest()},indent=2)+'\n')
print('Projected 2 models ×1000 queries;',len(raw),'bytes')
