# Caption Paths

An independent, code-aligned study of radius discretization in HierarCaps image–text retrieval, with a case-review application.

[Website](https://harsh 23 kashyap.github.io/caption-paths/) · [Original paper](https://arxiv.org/abs/2407.08521 v 2) · [Findings](FINDINGS.md)

Across 1,000 test images, visiting every radius change increases exact-reference recall for aligned CLIP from 45.175% to 48.8%, while precision falls from 14.628% to 11.715%. The 500-step control already reaches 48.325% recall. Paths become longer; the Python event traversal remains slower. This is not a semantic-model improvement or a full paper reproduction.

The website compares all three saved paths, loads original caption labels on request with a pinned-source hash check, and exports cases with local review notes. It performs no inference and uploads no notes. Original images, full captions, model weights and upstream code are not bundled.

## Inspect the saved experiment

Python 3.12, dependencies in `requirements-lock.txt`:

```sh
python 3 -m venv .venv
.venv/bin/pip install -r requirements-lock.txt
.venv/bin/python check.py results/first
.venv/bin/python check.py results/shared-order
.venv/bin/python check_site.py
.venv/bin/python -m http.server 8000 --directory website
```

The checker verifies all 8 M scores from saved vectors, every path and metric, and bootstrap intervals. First/fresh evidence is preserved in the execution record; the public bundle includes first results and the corrected shared-sort analysis plus their equality proof. The failed shared-sort attempt is documented and retained separately; no failed output is used by the site.

## Recollect from source

`acquire_sources.py` downloads the pinned source CSV/images and exact model checkpoint files without executing remote code. Review the source data/model terms first. Then run:

```sh
.venv/bin/python acquire_sources.py
.venv/bin/python collect.py results/new-collection
.venv/bin/python analyze.py results/new-collection
.venv/bin/python check.py results/new-collection
```

Collection is CPU-only, single torch thread. It validates every image and model-file hash. Use a new output directory: existing results are never overwritten. Saved protocol and implementation limitations are in `PROTOCOL.md`, `IMPLEMENTATION_AMENDMENT.md`, `SHARED_ORDER_FAILURE.md` and `FINDINGS.md`. The source evaluator’s radius/first-prediction choices differ from Supplement B.5; that ambiguity is explicit.

Alper and Averbuch-Elor’s paper and source project own the underlying research/data. This repository contains the independent implementation, derived numerical outputs and review interface. It does not claim endorsement or collaboration. Browser checks and remaining manual gaps are in `QA.md`.
