import csv,hashlib,json
from pathlib import Path

def build():
 raw=Path('sources/hierarcaps_test.csv').read_bytes()
 assert hashlib.sha256(raw).hexdigest()=='3474564194fd2a85e1d8f4dbe6e040c795e94677b2982cfb161b14908cae33b0'
 rows=list(csv.DictReader(raw.decode().splitlines()));texts=[];lookup={};queries=[];flat=[]
 for row in rows:
  chain=[t.strip() for t in row['captions'].split('=>')];assert len(chain)==4 and all(chain)
  ids=[]
  for text in chain:
   if text not in lookup:lookup[text]=len(texts);texts.append(text)
   ids.append(lookup[text]);flat.append(lookup[text])
  queries.append({'id':row['id'],'image':row['image_url'].rsplit('/',1)[-1],'truth':ids})
 return {'dataset_sha256':hashlib.sha256(raw).hexdigest(),'queries':queries,'candidate_text_ids':flat,'text_sha256':[hashlib.sha256(t.encode()).hexdigest() for t in texts]},texts
if __name__=='__main__':
 c,_=build();Path('cohort.json').write_text(json.dumps(c,indent=2)+'\n');print(len(c['queries']),'queries;',len(c['text_sha256']),'unique texts;',len(c['candidate_text_ids']),'candidates')
