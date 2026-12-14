"""Independent reconstruction and candidate-dominance proof; no analyzer imports."""
import hashlib,json,math,sys
from pathlib import Path
import numpy as np

def check():
 p=Path(sys.argv[1]);c=json.loads(Path('cohort.json').read_text());canonical=np.asarray(c['candidate_text_ids']);summary=json.loads((p/'summary.json').read_text());rows=json.loads((p/'evaluated.json').read_text());rng=np.random.default_rng(20261214)
 for f,h in json.loads(Path('FREEZE.json').read_text()).items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
 for model in ['base','aligned']:
  z=np.load(p/f'{model}-vectors.npz');text=z['text'].astype(float);images=z['image'].astype(float);root=z['root'].astype(float);root/=math.sqrt(math.fsum(root*root));text/=np.sqrt(np.sum(text*text,axis=1))[:,None];images/=np.sqrt(np.sum(images*images,axis=1))[:,None];E=text[canonical];r=np.sqrt(np.sum((E-root)**2,axis=1));S=np.einsum('ij,kj->ik',images,E,optimize=True)
  geo=np.load(p/f'{model}-geometry.npz');assert np.allclose(r,geo['radii'],atol=2e-12,rtol=0);assert np.allclose(S,geo['scores'],atol=2e-12,rtol=0)
  # Scalar checks exercise a separate floating-point reduction path.
  for _ in range(64):
   q=int(rng.integers(1000));t=int(rng.integers(4000));assert abs(math.fsum(float(a)*float(b) for a,b in zip(images[q],E[t]))-S[q,t])<2e-12
  assert len(rows[model])==1000
  totals={name:{k:[] for k in ['precision','recall','f1','path_length','argmax_comparisons','radius_mask_tests']} for name in ['grid50','grid500','events']};taus=[];ties=0
  for qi,row in enumerate(rows[model]):
   q=c['queries'][qi];assert row['id']==q['id'] and row['truth']==q['truth'];scores=geo['scores'][qi];rr=geo['radii'];truth=set(q['truth'])
   for name,steps in [('grid50',50),('grid500',500),('events',None)]:
    got=row['methods'][name];path=got['path'];assert path and len({x['index'] for x in path})==len(path)
    if steps:
     expected=[];comparisons=0
     for radius in np.linspace(rr.min(),rr.max(),steps):
      eligible=np.where(rr<=radius)[0];maxval=np.max(scores[eligible]);winner=int(np.min(eligible[scores[eligible]==maxval]));comparisons+=len(eligible)-1
      if not expected or canonical[winner]!=canonical[expected[-1]['index']]:expected.append({'radius':float(radius),'index':winner})
     assert expected==path,(model,qi,name,'grid prediction mismatch')
     assert got['argmax_comparisons']==comparisons and got['radius_mask_tests']==steps*4000
    else:
     thresholds=np.array([a['radius'] for a in path]);indices=np.array([a['index'] for a in path]);assert thresholds[0]==rr.min();assert np.all(np.diff(thresholds)>0);assert np.all(rr[indices]==thresholds)
     # Every activating candidate is dominated by the emitted winner at that radius.
     at=np.searchsorted(thresholds,rr,side='right')-1;assert (at>=0).all();w=indices[at]
     assert np.all(rr[w]<=rr);assert np.all((scores[w]>scores)|((scores[w]==scores)&(w<=np.arange(4000))))
     # Each recorded event is globally optimal among all then-eligible candidates.
     for event in path:
      eligible=np.where(rr<=event['radius'])[0];maximum=np.max(scores[eligible]);winner=int(np.min(eligible[scores[eligible]==maximum]));assert winner==event['index']
     assert got['argmax_comparisons']==3999 and got['radius_mask_tests']==0
    pred={int(canonical[x['index']]) for x in path};tp=len(pred&truth);precision=tp/len(pred);recall=sum(x in pred for x in q['truth'])/4;f1=2*precision*recall/(precision+recall) if precision+recall else 0
    for key,value in [('precision',precision),('recall',recall),('f1',f1),('path_length',len(path))]:assert abs(got[key]-value)<1e-12
    for key in totals[name]:totals[name][key].append(got[key])
   radius=rr[qi*4:qi*4+4];concordant=sum((radius[a],a)<(radius[b],b) for a in range(4) for b in range(a+1,4));tau=(2*concordant-6)/6;assert abs(row['tau_d']-tau)<1e-12;taus.append(tau);tie=len(set(radius))<4;assert row['within_chain_radius_tie']==tie;ties+=tie
  expected=summary[model];assert expected['queries']==1000 and abs(expected['mean_tau_d']-np.mean(taus))<1e-12 and expected['radius_tie_chains']==ties
  for name,metrics in totals.items():
   for metric,values in metrics.items():assert abs(expected['methods'][name][metric]-np.mean(values))<1e-10
  for control in ['grid50','grid500']:
   for metric in ['precision','recall','f1']:
    x=np.asarray(totals['events'][metric])-np.asarray(totals[control][metric]);got=expected['paired_differences']['events_minus_'+control][metric];assert abs(got['mean']-x.mean())<1e-12
    assert [got[k] for k in ['improved','worsened','tied']]==[int((x>1e-12).sum()),int((x< -1e-12).sum()),int((abs(x)<=1e-12).sum())]
    generator=np.random.default_rng(20261214);bs=[]
    for _ in range(50):bs.extend(np.mean(x[generator.integers(0,1000,size=(100,1000))],axis=1))
    assert np.allclose(np.quantile(bs,[.025,.975]),got['bootstrap95'],atol=1e-12,rtol=0)
  print(model,': all4M scores and1000 queries checked; every radial activation dominated, all grid paths/metrics/CIs match',flush=True)
if __name__=='__main__':check()
