import json,sys,time
from pathlib import Path
import numpy as np

NBOOT=5000
SEED=20261214

def features(path,cohort):
 z=np.load(path);text=z['text'].astype(np.float64);image=z['image'].astype(np.float64);root=z['root'].astype(np.float64)
 text/=np.linalg.norm(text,axis=1)[:,None];image/=np.linalg.norm(image,axis=1)[:,None];root/=np.linalg.norm(root)
 E=text[cohort['candidate_text_ids']];return np.linalg.norm(E-root,axis=1),image@E.T

def sampled(scores,radii,steps,canonical):
 path=[];comparisons=0;thresholds=np.linspace(radii.min(),radii.max(),steps)
 for t in thresholds:
  eligible=np.flatnonzero(radii<=t);best=eligible[np.argmax(scores[eligible])];comparisons+=max(0,len(eligible)-1)
  if not path or canonical[path[-1]['index']]!=canonical[best]:path.append({'radius':float(t),'index':int(best)})
 return path,comparisons

def event_search(scores,radii,canonical,radial_order):
 order=radial_order;path=[];winner=None;start=0;comparisons=0
 while start<len(order):
  end=start+1
  while end<len(order) and radii[order[end]]==radii[order[start]]:end+=1
  group=order[start:end];best=int(group[np.argmax(scores[group])]);comparisons+=len(group)-1
  if winner is None:winner=best
  else:
   comparisons+=1
   if scores[best]>scores[winner] or (scores[best]==scores[winner] and best<winner):winner=best
  if not path or canonical[path[-1]['index']]!=canonical[winner]:path.append({'radius':float(radii[group[0]]),'index':int(winner)})
  start=end
 return path,comparisons

def metrics(path,truth,canonical):
 got={canonical[p['index']] for p in path};gt=set(truth);p=len(got & gt)/len(got);r=sum(x in got for x in truth)/4
 return {'precision':p,'recall':r,'f1':2*p*r/(p+r) if p+r else 0,'path_length':len(path)}

def ci(values):
 x=np.asarray(values);rng=np.random.default_rng(SEED);means=[]
 for offset in range(0,NBOOT,100):means.extend(x[rng.integers(0,len(x),size=(100,len(x)))].mean(axis=1).tolist())
 return np.quantile(means,[.025,.975]).tolist()

def main():
 p=Path(sys.argv[1]);c=json.loads(Path('cohort.json').read_text());canonical=c['candidate_text_ids'];evaluated={};summary={};timing=[]
 for model in ['base','aligned']:
  radii,S=features(p/f'{model}-vectors.npz',c);np.savez_compressed(p/f'{model}-geometry.npz',radii=radii,scores=S);out=[];elapsed={k:0. for k in ['grid50','grid500','events']}
  sort_start=time.perf_counter();radial_order=np.argsort(radii,kind='stable');sort_seconds=time.perf_counter()-sort_start
  for qi,q in enumerate(c['queries']):
   record={'id':q['id'],'truth':q['truth'],'methods':{}}
   for name,steps in [('grid50',50),('grid500',500),('events',None)]:
    start=time.perf_counter();path,comparisons=event_search(S[qi],radii,canonical,radial_order) if steps is None else sampled(S[qi],radii,steps,canonical);elapsed[name]+=time.perf_counter()-start
    record['methods'][name]={'path':path,'argmax_comparisons':comparisons,'radius_mask_tests':0 if steps is None else steps*len(radii),**metrics(path,q['truth'],canonical)}
   rs=radii[qi*4:qi*4+4];order=np.argsort(rs,kind='stable');inv=sum(order[a]>order[b] for a in range(4) for b in range(a+1,4));record['tau_d']=1-inv/3;record['within_chain_radius_tie']=len(set(rs))<4;out.append(record)
   if qi%200==0:print(model,'analyzed',qi,'/1000',flush=True)
  evaluated[model]=out;ss={'queries':1000,'mean_tau_d':float(np.mean([r['tau_d'] for r in out])),'radius_tie_chains':sum(r['within_chain_radius_tie'] for r in out),'methods':{},'paired_differences':{}}
  for name in ['grid50','grid500','events']:
   ss['methods'][name]={k:float(np.mean([r['methods'][name][k] for r in out])) for k in ['precision','recall','f1','path_length','argmax_comparisons','radius_mask_tests']}
  for control in ['grid50','grid500']:
   ss['paired_differences']['events_minus_'+control]={}
   for metric in ['precision','recall','f1']:
    diff=[r['methods']['events'][metric]-r['methods'][control][metric] for r in out];ss['paired_differences']['events_minus_'+control][metric]={'mean':float(np.mean(diff)),'bootstrap95':ci(diff),'improved':sum(v>1e-12 for v in diff),'worsened':sum(v< -1e-12 for v in diff),'tied':sum(abs(v)<=1e-12 for v in diff)}
  summary[model]=ss;timing.append({'model':model,'shared_sort_seconds':sort_seconds,'retrieval_seconds':elapsed});print(json.dumps(ss,indent=2),flush=True)
 (p/'evaluated.json').write_text(json.dumps(evaluated,indent=2)+'\n');(p/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');(p/'analysis-timing.json').write_text(json.dumps(timing,indent=2)+'\n')
if __name__=='__main__':main()
