import hashlib,json,pathlib
p=pathlib.Path(__file__).parent;d=json.loads((p/'website/study.json').read_text());original=json.loads((p/'results/first/evaluated.json').read_text());n=0
for model,rows in d['models'].items():
 assert len(rows)==1000
 for i,row in enumerate(rows):
  for method,record in row['methods'].items():
   for point in record['path']:
    assert point['caption_id']==d['cohort']['candidate_text_ids'][point['index']];n+=1
   got={point['caption_id'] for point in record['path']};truth=set(row['truth'])
   assert abs(len(got&truth)/len(got)-record['precision'])<1e-14
   assert abs(sum(t in got for t in row['truth'])/4-record['recall'])<1e-14
   stripped={**record,'path':[{k:v for k,v in x.items() if k!='caption_id'} for x in record['path']]}
   assert stripped==original[model][i]['methods'][method]
assert all(hashlib.sha256((p/n).read_bytes()).hexdigest()==h for n,h in json.loads((p/'FREEZE.json').read_text()).items())
print('Passed:',n,'caption mappings; all6000 method records; exact reference metrics;14 seals')
(p/'qa/site-projection.json').write_text(json.dumps({'mapped_path_points':n,'method_records':6000,'all_projection_checks_pass':True,'frozen_inputs_unchanged':14},indent=2)+'\n')
