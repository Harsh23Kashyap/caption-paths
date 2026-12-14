# Caption Paths: first benchmark findings

Checking every radial activation recovers reference captions missed by a 50-point grid, while reducing reference precision and F1. The result is a longer, complete retrieval path on fixed embeddings. It does not improve the semantic model, and the current Python implementation is slower despite making fewer counted argmax comparisons.

The prospective protocol was committed at716e42e before model forward calls. This run uses all 1,000 released HierarCaps test images, with 4,000 candidate caption instances representing 3,132 unique texts. Both the pretrained and authors' aligned CLIP-B checkpoints are pinned. The independent checker passed both models before the first outputs were preserved at8a384d2. The unchanged fresh collection also passed the independent checker. Every saved vector and geometry array has maximum absolute difference0; prediction, summary and metadata JSON files are byte-identical. All14 frozen inputs remain unchanged.

## Observed metrics

All values below are image-mean percentages. Precision counts exact matches to the supplied reference captions, not independently judged semantic relevance.

| Checkpoint | Search | Reference precision | Tier recall | F1 | Mean path points |
|---|---|---:|---:|---:|---:|
| Base CLIP-B | Grid50 |13.977|33.550|19.515|9.854|
| Base CLIP-B | Grid500 |12.939|35.725|18.772|11.460|
| Base CLIP-B | Every activation |12.809|36.000|18.670|11.653|
| Aligned CLIP-B | Grid50 |14.628|45.175|21.944|12.917|
| Aligned CLIP-B | Grid500 |11.951|48.325|18.967|17.304|
| Aligned CLIP-B | Every activation |11.715|48.800|18.689|17.903|

For the aligned model, Events minus Grid50 adds 3.625 percentage points of recall (paired image-bootstrap 95% interval 3.075 to 4.200), while losing 2.913 points of reference precision (−3.156to−2.680) and 3.255 points of F1 (−3.574to−2.939). The base model has the same direction of tradeoff: recall+2.450points, precision−1.168points, F1−0.845points.

The stronger 500-step control captures most of the extra recall. Aligned Events minus Grid500 adds 0.475 points of recall (interval 0.275 to 0.700), loses 0.236 points of precision and 0.278 points of F1. The base model gains 0.275 points of recall while losing 0.130 points of precision and 0.102 points of F1. All paired results and intervals are saved in results/first/summary.json. Intervals describe this benchmark and are not multiple-testing significance claims.

Recall improves on 140 aligned queries versus Grid50 and 19 versus Grid500, with no recall loss. That nonloss is structural: the complete event path includes the grid's winners. It is not evidence that the model understands more images. Longer paths can add many valid but unannotated captions as well as irrelevant ones; these reference-match metrics cannot distinguish those cases. We did not collect new human relevance judgments.

Mean caption-radius ordering tau_d is 0.890 for base and 0.987 for aligned, with no within-chain radius ties. These are checkpoint diagnostics shared by all search methods. They do not establish a search-method gain.

## Work and measured time

Each event search makes 3,999 counted argmax comparisons per image. Grid50 makes 122,305 for base and 129,236 for aligned; Grid500 makes 1,227,344 and 1,297,502 respectively. The event method also avoids repeated radius-mask tests. These counts exclude shared cosine scoring and embeddings, and exclude the per-model radius sorting step. They are algorithmic accounting, not end-to-end inference speedups.

The first measured retrieval times over all 1,000queries were:

| Checkpoint | Grid50 | Grid500 | Events |
|---|---:|---:|---:|
| Base |0.255s|2.370s|3.176s|
| Aligned |0.262s|2.464s|3.166s|

This event implementation spends time in Python grouping/control flow. Its smaller comparison count does not translate into a faster observed run. Timings are single-run observations on this machine, with collection and shared array preparation accounted for separately. No hardware-general claim is justified.

## What was checked

The independent checker reconstructs all 8 million cosine scores from saved text/image vectors and verifies all radii. It also makes 128 seeded scalar dot checks, reconstructs all 50/500-grid paths, and checks every emitted event winner against the full then-eligible candidate set. A separate dominance witness checks every one of the 4,000 candidate activations for each image and model, establishing no candidate was skipped relative to the saved numerical arrays. Metrics, tie rules, caption-ID mappings, query counts and all paired bootstrap intervals are recomputed without importing the analyzer or collector.

Four authored algorithm fixtures separately cover a missed intermediate winner, simultaneous activations, equal-score/index ties and repeated canonical text. Those correctness fixtures are not the benchmark results above.

## Source and scope

Source: Morris Alper and Hadar Averbuch-Elor, Emergent Visual-Semantic Hierarchies in Image-Text Representations, ECCV2024, arXiv2407.08521v2. Released evaluation pin c8ddc41cdb0fcdf39f711875c9c72c14bbbbb0dc. Source CSV/image/model hashes and current checkpoint revisions are preserved.

The paper's supplementary retrieval description differs from the inspected code in radial range and treatment of the first prediction. This study follows the code's global-radius range and retained first prediction. It independently implements the search with float64 analysis on normalized saved vectors and deduplicated batched inference. These choices can differ from the original float32/per-row execution. The reported paper's full metric table is not claimed reproduced, and the discrepancy is not an author-confirmed bug.

No model training, test-set tuning, new captions, new human annotation or advising/contact inference was performed. The public application should expose the precision/recall tradeoff, source-bound paths and review/export workflow. Original photos, full captions and unlicensed upstream source will remain outside the public bundle; optional caption labels can be loaded from the pinned original source in the user's browser.

## Retained implementation correction

Manual review found that the original analyzer repeats the identical radius sort per query, while the protocol describes sharing that order per checkpoint. Original code, both collections and timings are retained. A posthoc technical amendment at302b4f2 derives a shared-order analyzer with exactly four source replacements. It changes no predictions or scientific endpoints and uses the existing saved vectors. Its separate timing and full independent check are pending; no corrected performance claim is made yet.

## Corrected shared-sort validation

The corrected amendment passed the independent checker for both models. Evaluated paths, summary metrics, saved vectors and geometry are byte-identical to the first run; all 14 frozen inputs are unchanged. Shared sorting took 0.00124 s (base) and 0.000204 s (aligned). Event traversal still took 3.139 s for each model, compared with 0.278/0.287 s for Grid50 and 2.481/2.578 s for Grid500. These single CPU timing observations do not support a wall-clock speedup. The failed first optimization remains separately preserved and excluded. See `results/shared-order-proof.json`.
