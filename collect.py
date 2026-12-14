import gc,hashlib,json,os,sys,time
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor,CLIPConfig,CLIPModel
from build_cohort import build

def main():
 out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False);cohort,texts=build();assert cohort==json.loads(Path('cohort.json').read_text())
 torch.set_num_threads(1);torch.manual_seed(0)
 images=json.loads(Path('IMAGE_INPUTS.json').read_text())['images']
 for name,digest in images.items():assert hashlib.sha256((Path('sources/images')/name).read_bytes()).hexdigest()==digest,name
 metadata=json.loads(Path('MODEL_INPUT_VALIDATION.json').read_text());timings=[]
 for k,row in enumerate(metadata):
  name=['base','aligned'][k];cache=Path.home()/'.cache/huggingface/hub'/('models--'+row['model'].replace('/','--'))/'snapshots'/row['revision']
  for f,h in row['files'].items():assert hashlib.sha256((cache/f).read_bytes()).hexdigest()==h,f
  start=time.perf_counter();model=CLIPModel(CLIPConfig.from_pretrained(cache,local_files_only=True));state=torch.load(cache/'pytorch_model.bin',map_location='cpu',weights_only=True)
  for key in row['legacy_position_id_buffers_omitted']:state.pop(key)
  model.load_state_dict(state,strict=True);del state;model.eval();proc=AutoProcessor.from_pretrained(cache,local_files_only=True)
  chunks=[];lengths=[]
  with torch.inference_mode():
   for offset in range(0,len(texts),16):
    batch=texts[offset:offset+16];lengths.extend(len(x) for x in proc.tokenizer(batch,truncation=False)['input_ids']);inp=proc(text=batch,padding=True,truncation=True,return_tensors='pt');v=model.get_text_features(**inp);v=v/v.norm(dim=-1,keepdim=True);chunks.append(v.numpy())
    if offset%512==0:print(name,'texts',offset,'/',len(texts),flush=True)
   inp=proc(text=[''],padding=True,truncation=True,return_tensors='pt');r=model.get_text_features(**inp)[0];r=r/r.norm();root=r.numpy()
   text_vectors=np.concatenate(chunks);image_vectors=[]
   for offset in range(0,len(cohort['queries']),8):
    batch=[]
    for q in cohort['queries'][offset:offset+8]:
     with Image.open(Path('sources/images')/q['image']) as im:batch.append(im.convert('RGB').copy())
    inp=proc(images=batch,return_tensors='pt');v=model.get_image_features(**inp);v=v/v.norm(dim=-1,keepdim=True);image_vectors.append(v.numpy())
    if offset%128==0:print(name,'images',offset,'/',len(cohort['queries']),flush=True)
   image_vectors=np.concatenate(image_vectors)
  assert text_vectors.shape==(3132,512) and image_vectors.shape==(1000,512) and root.shape==(512,)
  assert all(np.isfinite(v).all() for v in [text_vectors,image_vectors,root])
  np.savez_compressed(out/f'{name}-vectors.npz',text=text_vectors,image=image_vectors,root=root)
  (out/f'{name}-metadata.json').write_text(json.dumps({'model':row['model'],'revision':row['revision'],'device':'cpu','threads':1,'text_batch':16,'image_batch':8,'unique_texts':len(texts),'images':1000,'text_token_lengths':lengths,'truncated_text_count':sum(n>77 for n in lengths),'token_limit':77,'legacy_position_id_buffers_omitted':row['legacy_position_id_buffers_omitted']},indent=2)+'\n')
  timings.append({'model':name,'collection_seconds':time.perf_counter()-start});print(name,'collection complete',flush=True);del model,proc,text_vectors,image_vectors,root;gc.collect()
 (out/'collection-timing.json').write_text(json.dumps(timings,indent=2)+'\n')
if __name__=='__main__':main()
