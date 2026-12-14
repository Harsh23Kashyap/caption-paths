# Radial Event Retrieval: prospective protocol

Frozen before any model forward call or benchmark score. This protocol supersedes the unrun draft, which remains in history. No test outcomes are known at freeze.

## Question and reference

Does checking every radial candidate activation improve the precision/recall tradeoff of hierarchical retrieval relative to a fixed radial grid? Compare the released HierarCaps evaluation's50step reference, a stronger500step control, and exact activation-event search, with the same embeddings and candidate set.

Source: Alper and Averbuch-Elor, Emergent Visual-Semantic Hierarchies in Image-Text Representations, ECCV2024, arXiv2407.08521v2. Full34pagepaper and released evaluation path read. Source pin c8ddc41cdb0fcdf39f711875c9c72c14bbbbb0dc.

The paperB.5 describes an image-dependent radial range and omission of the first prediction. The inspected code instead uses global minimum-to-maximum candidate radius and retains the first prediction. Our reference deliberately follows the latter. This is a code-aligned independent evaluation, not a claim of byte-identical execution of the original code or full paper replication. Numerical conventions below are explicit.

## Fixed inputs

All1,000 released test rows, each with a unique image and four positive caption tiers. CSV SHA2563474564194fd2a85e1d8f4dbe6e040c795e94677b2982cfb161b14908cae33b0. No train data, test-item selection, new labels or LLM calls. Image hashes fixed in IMAGE_INPUTS.json and decoded before freeze. Input inventory and current model metadata were gathered before outcomes.

Normalize captions only with Python strip after splitting on=>. There are4,000 candidate instances and3,132 unique texts. Deduplicate exact text for inference, map back to the4,000 original positions for retrieval. Ground-truth equality is exact normalized text equality, represented by canonical integer IDs. No author dataset captions or images need be redistributed in the public release; hashes, IDs and our numerical outputs support independent review. Source acquisition remains local.

Models:
- openai/clip-vit-base-patch32, revision3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268.
- malper/hierarcaps-clip-b, revision9f253278f4e27a84884eaf1a0ca006ed2fa0f92e.

Their complete consumed file hashes and zero-forward-call strict loading preflight are in MODEL_INPUT_VALIDATION.json. Both are available locally. Load state dictionaries with weights_only=True and strict=True, omitting only the base checkpoint's two recorded legacy position_ids buffers. No other missing or unexpected state keys allowed. CPU float32 evaluation, one torch thread, seed0, text batch16 and image batch8. Normalize output vectors in torch. Empty-string text vector is the root. Use the pinned processors, padding and truncation, maximum77tokens; report actual truncation counts. No training or alternate checkpoint. Save all text/image/root vectors. Inference is local, with no participant input or model endpoint.

For analysis, promote saved vectors to float64 and normalize once more, then calculate Euclidean distances to the unit-normalized root and image-caption cosine scores. This choice and batched deduplication can differ numerically from the published float32/per-row implementation; no exact match to reported paper metrics is presumed. All three retrieval methods share these identical arrays.

## Algorithms and ties

Grid50 and Grid500 use NumPy linspace over global rmin..rmax, inclusive, with50 or500points. At each radius select maximum cosine among all eligible original candidate positions. Equal cosines choose the lowest original candidate position. Collapse only adjacent identical canonical text IDs in the resulting path. The initial prediction is retained for every method.

Event search groups candidates by exactly equal float64 radii, in ascending order. For each group it considers all new candidates, updating the global maximum cosine with the same lowest-index tie-break, then emits a path point only if the winning canonical text ID changed. It visits every activation group and therefore has no grid discretization, conditional on these saved numerical arrays. It is not a new semantic model or proof of entailment. Report number of path points and the complete path/radius/winner witness per query.

## Endpoints and controls

Primary: image-mean paired differences, Events minus Grid50, in precision and recall, separately for base and aligned models. Precision is fraction of unique retrieved canonical text IDs in the query's four-tier truth set. Recall is fraction of four truth tiers represented anywhere in the path. F1 and path length are secondary. Compare Events minus Grid500 as a strong control. Do not call a recall gain an overall improvement when precision falls. Report improved/worsened/tied query counts for every metric.

Also report mean tau_d using stable argsort of each query's four caption radii versus natural tier order, matching the code's ordering interpretation. Explicitly count within-chain radius ties. This is a checkpoint diagnostic, not a search algorithm gain. Benchmark labels are taken as supplied; no independent human validation is claimed.

For every paired metric, use5,000 image-level bootstrap draws of1,000images with replacement, seed20261214, percentile95%intervals. Same deterministic draws for comparisons. Treat these as conditional benchmark uncertainty, without multiple-testing significance claims or population/generalized guarantees.

Efficiency: count eligible-value argmax comparisons (n_eligible−1 at each grid point; n_candidates−1 for event search) and radius-mask tests (steps×n_candidates for grids). Event sorting is shared per model and excluded from that comparison count; disclose it. Cosine scoring, embeddings and model loading are shared work, never count their elimination as a speedup. Retain single-run retrieval wall time and collection time separately as observations, not a hardware-general performance claim.

## Validation and preservation

Independent checker imports neither analyzer nor collector. Reconstruct every cosine/radius from saved vectors using independent NumPy operations, plus64 seeded scalar dot checks per model. Reconstruct every grid path and all metrics/paired intervals. For event paths, independently verify every emitted winner is the correct global argmax at its radius and every one of the4,000activating candidates is dominated by the path's current winner at its activation, with tie rules. This checks completeness without running the same sweep implementation as its oracle.

Run meaningful small algorithm fixtures before benchmark scoring: a deliberately missed intermediate winner, simultaneous radius activation, equal-score/index ties, duplicate canonical texts. These authored correctness fixtures are separate from the real benchmark.

Preserve first collection and analysis in Git before unchanged fresh collection. Require embedding values within1e−7 and geometry within1e−6 between runs, with actual maximum differences recorded. Prediction paths, metrics and summaries must be identical. Timing files may differ. Preserve failed attempts; no threshold, checkpoint, preprocessing or input retuning based on outcomes. Technical corrections must be recorded explicitly, with scientific endpoint changes requiring prospective amendment before any further run.

## Application

Build a practical root-to-detail retrieval review, showing the three paths and precision/recall/cost tradeoffs, not just a paper summary. Use source-bound query IDs and numerical evidence. Do not bundle original images, full captions or unlicensed upstream code. Local caption/matrix import or authored illustrative examples must be clearly separated from observed benchmark results. No live model or user-text upload is required. Preserve all limitations and failures; no advising/contact availability or author endorsement is implied.
