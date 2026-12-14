# Shared-order correction after original outcomes

The frozen analyzer sorts the same candidate radii inside event_search for every query. The protocol describes a per-model shared sort. Manual source review found that mismatch after the first and unchanged fresh runs. Original code, both collections, results and timings remain unchanged.

A derived analyzer now computes that stable radius order once per checkpoint and passes it to the same event sweep. No thresholds, scores, precision, recall, ties, bootstrap settings, cohort or model parameters change. This is a posthoc implementation correction, not a prospectively registered model improvement. Its timing has not been observed when this amendment is committed.

Derivation is checked directly against the sealed original source. Reuse the first saved vectors, run all three algorithms again, compare every path/metric/summary byte with the original, and run the independent checker on the corrected output. Keep sorting time explicit and separate from search timing. Do not infer an end-to-end or hardware-general speedup from operation counts.
