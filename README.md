# KV transfer measurement: scripts, simulator and raw logs

Companion artifact for the article
**"When Does the KV Transfer Matter? A Measurement Study of Prefill–Decode Disaggregated LLM Serving"** (Cheol Lee, submitted to IEEE Access).

It contains everything needed to regenerate every table and figure in the article from the recorded data, the raw client and server logs of every measurement, the scripts that ran on the GPU machines, and the discrete-event simulator used in the routing study.

## Layout
```
studies/s05-risk-aware-pd/
  experiments/eNN-*/   scripts run on the GPU machines (setup_pod.sh, run_all.sh, measure.py, load.py, ...) and a README per experiment
  experiments/e02-des/ discrete-event simulator (des.py), sweeps and tests
  analysis/            make_tables.py, make_figures.py, summarize_samples.py, e07_summary.py, overlap.py
results/s05-risk-aware-pd/
  eNN-*/summary*.json  per-experiment summaries
  eNN-*/raw/           raw client logs (timing.jsonl, load.jsonl), per-transfer logs (*_xfer.jsonl), server logs, environment
  e02-des/*.json       simulator results used in the article
  tables/, figures/    the generated tables (LaTeX bodies) and figures, with manifest.json
```

## Experiments and where they appear in the article
| Experiment | Machine (article label) | Article |
|---|---|---|
| e03-vllm-timing | same-host A (2× RTX 3090) | timing contract, Table "Token timing" |
| e04-transfer-share | M1 (2× A40) | TTFT breakdown |
| e05-concurrency-fastpath | M2 | concurrency, transport configurations |
| e07-gpu-direct | M3 | concurrency replication, GPU-direct attempt |
| e08-two-node-wan | WAN testbed (RTX 4090 → A40) | measurements across a 107 Mbit/s network |
| e09-model-size | M4 | 14B model, per-transfer times, overlap |
| e10-larger-samples | M5 | larger samples |
| e11-repeat-day | M6 | repeat on another day, UCX protocol log |
| e02-des | simulation | routing study (links-v3, measured-v4, baselines-v6, colo-sensitivity-v1) |

Software on the GPU machines: vLLM 0.34.0 with the NIXL connector (nixl 1.5.2), PyTorch 2.14.0 with CUDA 13.0, Qwen2.5 1.5B/7B/14B instruction models; see each `raw/*/env.txt`.

## Reproduce the tables and figures (CPU only, a few seconds)
```
uv sync
uv run python studies/s05-risk-aware-pd/analysis/make_tables.py    # writes results/s05-risk-aware-pd/tables/*.tex
uv run python studies/s05-risk-aware-pd/analysis/make_figures.py   # writes results/s05-risk-aware-pd/figures/*.pdf
uv run python studies/s05-risk-aware-pd/analysis/summarize_samples.py e10-larger-samples e10   # summary from raw logs
```
Percentiles are nearest-rank, `v[round(q (n - 1))]`.

## Re-run the simulator (CPU, about 1–3 minutes per sweep on 12 cores)
```
uv run python -m pytest -q studies/s05-risk-aware-pd/experiments/e02-des/test_des.py
uv run python studies/s05-risk-aware-pd/experiments/e02-des/sweep_links.py
uv run python studies/s05-risk-aware-pd/experiments/e02-des/sweep_measured.py
uv run python studies/s05-risk-aware-pd/experiments/e02-des/sweep_baselines.py
uv run python studies/s05-risk-aware-pd/experiments/e02-des/sweep_colo_sensitivity.py
```
Runs are deterministic; the sweeps overwrite the files in `results/s05-risk-aware-pd/e02-des/`.

## Re-run a measurement
Each `experiments/eNN-*/` directory holds the scripts that ran on a rented machine with two GPUs in `/workspace`: `setup_pod.sh` installs the stack, `run_all.sh` runs the experiment and writes the files found under `results/.../raw/`. Prices, machines and dates are in each experiment README. The experiment READMEs are the working notes written at the time, including approaches that were later revised.

## Provenance
Exported from the author's private research repository at commit `a6c020abcef2c37e5e939cdadb6db94c27630405`. Raw logs are unchanged; addresses that appear in them are loopback or private (10.x) addresses of rented machines.

## License
Code: MIT (`LICENSE`). Data, logs, tables and figures under `results/`: CC BY 4.0 (`LICENSE-DATA`).

## Citation
Release v1.0.0 (the version that matches the submitted article) is archived on Zenodo: https://doi.org/10.5281/zenodo.24906929 (concept DOI for all versions: https://doi.org/10.5281/zenodo.24906928).
```
@misc{kvartifact,
  author       = {Lee, Cheol},
  title        = {{KV} transfer measurement: scripts, simulator and raw logs},
  howpublished = {Zenodo},
  year         = {2026},
  note         = {Version 1.0.0},
  doi          = {10.5281/zenodo.24906929}
}
```
The article citation will be added after publication.
