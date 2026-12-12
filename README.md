# Prompted Contextual Vectors: Domain-Authored Concept Bottlenecks for Post-Delivery Phishing Triage

This repository is the reproducible double-blind artifact accompanying *"Prompted Contextual Vectors: Domain-Authored Concept Bottlenecks for Post-Delivery Phishing Triage"*.

It contains:
- Complete email canonicalization, nine-cue pure-risk rubric prompts & strict JSON schemas (Appendix A), lightweight local classification heads (`LogReg` and `GBDT`, Appendix B), and evaluation/calibration metrics (`src/pcv/`).
- All three author-constructed synthetic spear-phishing and workflow suites (`data/synthetic/`) together with all fictional organization knowledge graphs (`data/kgs/`).
- Text-free SHA-256 dataset manifests for all **45,888 unique deduplicated emails** (Table 2), text-free schema-validated LLM extraction logs (`results/llm_logs/`), and compact non-LLM baseline score archives (`results/summaries/`) enabling **full $0-API-cost reproduction** of every table (Tables 2–6) and figure (Figures 1–3) in the paper.
- A standalone asynchronous OpenRouter / OpenAI-compatible extractor (`scripts/extract_pcv.py`) for running PCV on new email corpora.

---

## Repository Layout

```text
.
├── src/pcv/
│   ├── config.py          # Pinned M=3 open-weight extractors & nine pure-risk cues
│   ├── prompts.py         # Verbatim Appendix A prompts (PCV, Direct-ZeroShot, Direct-Rubric-1D, ChatSpamDetector)
│   ├── text_clean.py      # Symmetric non-destructive canonicalizer & Format-Only features
│   ├── metrics.py         # Pessimistic error scoring, held-out threshold calibration, CIs, Krippendorff's alpha
│   └── models.py          # Fixed-default LogReg, GBDT (CatBoost), and TF-IDF heads
├── data/
│   ├── kgs/
│   │   ├── alderwick_systems_xl.json      # Procedurally built fictional org KG (147 nodes, 454 edges)
│   │   ├── streamvibe_corporatebench.json # Converted Apache-2.0 CorporateBench KG (199 nodes, 709 edges)
│   │   └── synthorg10_kgs.json            # 10 fictional industry KGs (36 employees each)
│   └── synthetic/
│       ├── paired_workflows_3882.jsonl.gz # Pipeline A: 1,941 lures + 1,941 matched benign counterparts
│       ├── synthorg10_2000.jsonl.gz       # Pipeline B: 1,000 lures + 1,000 action-bearing benign workflows
│       └── recon_kg_334.jsonl.gz          # Awareness-simulation KG+OSINT suite (334 anonymized lures)
├── manifests/
│   ├── dataset_manifest.jsonl.gz          # Text-free SHA-256 & group metadata for all 45,888 unique emails
│   └── static_stealth_manifest.jsonl.gz   # Text-free metadata for Qwen3.8 & unseen Mistral-24B static rewrites
├── results/
│   ├── llm_logs/                          # Curated text-free JSONL.GZ concept vectors & scalar baseline logs
│   └── summaries/                         # Compact baseline prediction arrays & GPU/ablation summaries
├── scripts/
│   ├── reproduce_tables.py                # Reproduces Tables 2–6 & Sections 6–7 statistics at $0 API cost
│   ├── reproduce_figures.py               # Regenerates Figures 1–3 vector PDFs in figures/
│   ├── extract_pcv.py                     # Standalone live OpenRouter / OpenAI-compatible 9-cue extractor
│   └── audit_anonymity_and_security.py    # Automated privacy, anonymity, and credential hygiene audit
├── figures/                               # Generated publication-grade vector PDFs (blank PDF metadata)
└── tests/
    └── test_core.py                       # Unit tests for preprocessing, rubrics, metrics, and manifest integrity
```

---

## Quickstart: Full $0-API-Cost Reproduction

Tested with Python 3.10–3.12 on Linux/macOS (CPU-only, ~1–2 minutes total runtime, **$0 API spend**):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# 1. Run unit tests
pytest -q

# 2. Reproduce Tables 2, 3, 4A, 4B, 5A, 5B, 6 and Sections 6–7 inline statistics
python scripts/reproduce_tables.py

# 3. Regenerate vector PDF figures (figures/fig1..3.pdf) from reproduced_results.json
python scripts/reproduce_figures.py

# 4. Run the automated anonymity, privacy, and security hygiene check
python scripts/audit_anonymity_and_security.py
```

---

## Dataset Coverage and Third-Party Sources (Table 2: 45,888 Emails)

All 45,888 unique deduplicated emails are indexed by normalized SHA-256 hash and group identifier in `manifests/dataset_manifest.jsonl.gz` with complete 9-cue PCV extraction logs in `results/llm_logs/pcv_core.jsonl.gz`.

| Tier | Corpus | Type | Count (Phish / Ham) | Availability in This Artifact |
| :--- | :--- | :--- | ---: | :--- |
| 1A | Bulk Phish (`PhishPot`, `Nazario`) | Real | 3,922 (3,922 / 0) | Manifest + text-free logs; public upstream feeds |
| 1A | Bulk Benign (`Enron`, `HardHam`, `Apache`) | Real | 4,962 (0 / 4,962) | Manifest + text-free logs; public upstream corpora |
| 1A | Archival Calibration (`Enron`, `Apache`, `GNU`, `SA`) | Real | 10,250 (0 / 10,250) | Manifest + text-free logs; public upstream corpora |
| 1A | Archival Test (`Enron`, `Apache`, `SA`) | Real | 10,398 (0 / 10,398) | Manifest + text-free logs; public upstream corpora |
| 1B | `Real Mailbox` | Real | 1,641 (0 / 1,641) | Manifest + text-free logs (private texts withheld) |
| 1B | `Real Org Mail` | Real | 2,000 (0 / 2,000) | Manifest + text-free logs (private texts withheld) |
| 1B | `SpaPhish` (CC BY 4.0) | Real | 1,395 (731 / 664) | Manifest (+ 3-expert labels) + logs; obtain raw text from upstream release |
| 2A | `SpearPhishMX` | Hybrid | 3,004 (1,890 / 1,114) | Manifest + text-free logs; obtain raw text from upstream release |
| 2A | `ePhishLLM` | Synthetic | 2,000 (1,000 / 1,000) | Manifest + text-free logs; obtain raw text from upstream release |
| 2A | `Jericho` (Jericho Security) | Synthetic | 100 (100 / 0) | Manifest + text-free logs (vendor texts withheld) |
| 2B | `Recon-KG` | Synthetic | 334 (334 / 0) | **Full JSONL.GZ included** (`data/synthetic/recon_kg_334.jsonl.gz`) |
| 2B | `Paired Workflows` (Pipeline A) | Synthetic | 3,882 (1,941 / 1,941) | **Full JSONL.GZ + KGs included** (`data/synthetic/paired_workflows_3882.jsonl.gz`) |
| 2B | `10-Org` (Pipeline B) | Synthetic | 2,000 (1,000 / 1,000) | **Full JSONL.GZ + KGs included** (`data/synthetic/synthorg10_2000.jsonl.gz`) |

---

## Live Concept Extraction on New Emails

To extract 9-cue PCV vectors (or single-score baseline probabilities) on any JSONL/JSONL.GZ email file using pinned zero-retention OpenRouter endpoints (`temperature=0`, `reasoning=OFF`, `data_collection="deny"`):

```bash
export OPENROUTER_API_KEY="sk-or-..."
python scripts/extract_pcv.py \
    --input data/synthetic/paired_workflows_3882.jsonl.gz \
    --output my_pcv_vectors.jsonl \
    --variant pcv \
    --models hy4,deepseek,glm \
    --limit 25
```

Pinned extractor endpoints in `src/pcv/config.py`:
- `hy4`: `tencent/hy4-flash` (`tencent/fp8`, reasoning disabled)
- `deepseek`: `deepseek/deepseek-v4.1-flash-1017` (`pearl-research/fp8`, `pareto-inference/fp8`, `deepinfra/fp8/flex`, reasoning disabled)
- `glm`: `z-ai/glm-5.3-flash` (`novita/fp8`, `streamlake/fp8`, `effort="minimal"`)

---

## Ethics, Privacy, and Responsible Release

- **Withheld private and vendor texts:** Raw correspondence from `Real Mailbox`, `Real Org Mail`, and the non-redistributable vendor `Jericho` dataset are excluded from this repository; only opaque hashed identifiers, aggregate metadata, and numeric concept vectors/scores are included.
- **Third-party corpora:** Public third-party datasets (`Enron`, `SpamAssassin`, `PhishPot`, `Nazario`, `SpaPhish`, `SpearPhishMX`, `ePhishLLM`) are not redistributed; SHA-256 hashes in `manifests/dataset_manifest.jsonl.gz` allow exact split alignment with upstream releases.
- **Dual-use restraint:** Turnkey adversarial rewrite prompts and raw stealth-rewrite email texts are withheld from public release (available to verified academic/defensive researchers upon request); text-free concept vectors and metadata in `manifests/static_stealth_manifest.jsonl.gz` enable complete verification of Table 6 and Figure 3(b).
- **Licensing:** Original code, rubrics, and author-generated datasets are released under the MIT License (see `LICENSE`). `data/kgs/streamvibe_corporatebench.json` is converted from CorporateBench under the Apache License 2.0.
