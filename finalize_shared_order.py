import hashlib,json,pathlib
p=pathlib.Path('.')
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
frozen=json.loads((p/'FREEZE.json').read_text())
assert all(sha(p/n)==h for n,h in frozen.items())
checks={n:(p/'results/first'/n).read_bytes()==(p/'results/shared-order'/n).read_bytes() for n in ['evaluated.json','summary.json','base-vectors.npz','aligned-vectors.npz','base-geometry.npz','aligned-geometry.npz']}
assert all(checks.values())
proof={'frozen_input_count':len(frozen),'frozen_inputs_unchanged':True,'first_and_corrected_byte_equality':checks,'independent_checker':'Terminal exit 0; both models, all 4M cosine scores and 1000 query paths checked per model.','source_commit':'1f16f8c','timing':json.loads((p/'results/shared-order/analysis-timing.json').read_text()),'timing_scope':'1000-query retrieval, excluding shared embeddings and score preparation; shared sort separately reported; one measurement, no speedup claim.','failed_attempt':'results/shared-order-failed retained; rejected by independent checker; not used in published findings.'}
(p/'results/shared-order-proof.json').write_text(json.dumps(proof,indent=2)+'\n')
with (p/'FINDINGS.md').open('a') as f:f.write('\n## Corrected shared-sort validation\n\nThe corrected amendment passed the independent checker for both models. Evaluated paths, summary metrics, saved vectors and geometry are byte-identical to the first run; all 14 frozen inputs are unchanged. Shared sorting took 0.00124 s (base) and 0.000204 s (aligned). Event traversal still took 3.139 s for each model, compared with 0.278/0.287 s for Grid50 and 2.481/2.578 s for Grid500. These single CPU timing observations do not support a wall-clock speedup. The failed first optimization remains separately preserved and excluded. See `results/shared-order-proof.json`.\n')
print('Shared-order equality and 14 seals passed')
