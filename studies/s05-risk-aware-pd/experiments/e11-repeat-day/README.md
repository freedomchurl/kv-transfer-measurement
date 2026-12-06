# e11 · Repeat of e10 on another day (2026-12-02)

Purpose: one repeat measurement on another day and another machine, requested before IEEE Access submission.
Procedure identical to e10 (7B and 14B, 30 requests per prompt size, 48 per concurrency cell, per-transfer log),
with two changes: vLLM 0.34.0 and nixl 1.5.2 pinned (e10 installed unpinned; these were the current releases),
and `UCX_PROTO_INFO=y` on both P/D servers so the transport is recorded on this machine (missing for M1, M4, M5).
Pod: RunPod secure 2× A40 (no community stock after four attempts; secure explicitly approved by the user 2026-12-02, $1.18/h, about 1.5–2.5 h). Terminated after the run.
Results: `results/s05-risk-aware-pd/e11-repeat-day/raw/e11/`.
