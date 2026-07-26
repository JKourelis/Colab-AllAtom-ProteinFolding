# Colab_ColabFold

Google Colab notebook running **ColabFold** (`colabfold_batch`, AlphaFold2 / AF2-multimer)
on the shared 7-cell house template with calibration-based parallel GPU multiloading.

- **Cell 0** header; **Cell 1** kernel restart; **Cell 2** upload CSV + Google Drive;
  **Cell 3** install `colabfold[alphafold]==1.6.1` + JAX (cuda12; cuda13 on Blackwell) + ipSAE_batch;
  **Cell 4** CSV -> FASTA processor (protein-only; complex = colon-joined chains);
  **Cell 5** ColabFold + MSA + ipSAE params; **Cell 6** calibration-based parallel run + ipSAE + Drive upload.
- **MSA**: reuses the same pre-computed MSA folder as the Protenix/Chai notebooks (run-once-reuse);
  otherwise ColabFold runs its own MMseqs2 (MSA server) search. `use_msa=False` folds single-sequence.
- **Interface scoring**: ipSAE_batch with `--backend colabfold`, run off the scheduler thread.
- **JAX compile cache**: persisted to `<results folder>/jax_cache/` on Drive and restored
  next session (`reuse_jax_cache`, Cell 5). XLA compilation measured 30-55% of each job's
  wall clock, and `/content` is wiped every session. The cache key is
  `<gpu>_jax<ver>_cf<ver>.zip`, so a different GPU or a Colab image bump is a clean miss
  rather than a wrong hit. Only ColabFold needs this: it is the sole JAX notebook.
- **No autopurge** (per project decision).

Built by transforming the Chai1 notebook (shared upload cell + calibration scheduler reused verbatim).

## Measured on a 3-job T4 run (2026-07-24, 246/176/88 residues)

| | |
|---|---|
| Total wall clock | ~508 s for 3 jobs (~600-630 s if run strictly sequentially) |
| XLA compile per job | 78 s / 114 s / 36 s -- **30-55% of each job** |
| Steady-state inference | 26.5 / 15.1 / 4.8 s per model |
| ipSAE per job | 12-16 s, ~75% of it PNG rendering (hence `ipsae_png=False` by default) |

The GPU is not the bottleneck at these sizes: per-model times stayed flat while two jobs
ran concurrently. Compilation is, and it contends on Colab's 2 vCPUs -- which is why the
compile cache is the biggest available lever.

## Scheduler fix (2026-07-26, applied to all seven folding notebooks)

The calibration-based parallel scheduler could hang: `try_launch_next()` is only reachable
from the job-completion branch, so with nothing running and jobs still pending the main
loop spun on `time.sleep(2)` forever and the sequential fallback below it was unreachable.
Reached either when the next job's VRAM estimate alone exceeded `safe_limit`, or once
`emergency_triggered` latched. Three changes:

- **stall guard** at the top of the loop: break out when nothing is running but jobs remain,
  so the existing sequential fallback actually runs;
- **`emergency` raised off `safe_limit`** -- launches are gated on *estimates*, so real
  usage grazing `safe_limit` must not latch the stop;
- **`skip_existing`** no longer ends the initial launch burst (ColabFold and Chai1 only;
  the other five already returned `True`).

`vram_limit` now defaults to **`0.95`** (slider max), up from `0.85`. A fixed
`0.95 * total` emergency ceiling would then have been *identical* to `safe_limit` on every
Colab GPU (T4 both 14.25 GB, L4 both 22.8, A100-40 both 38.0) -- reinstating the very
equality that stranded jobs -- so the threshold is derived from `safe_limit` instead:

```python
emergency = min(total_gpu_vram - 0.25, max(safe_limit + 0.5, total_gpu_vram * 0.97))
```

verified strictly between `safe_limit` and `total` for 15/16/24/40/80 GB at every slider
position. Note the headroom this leaves: at `0.95` a T4 keeps ~0.75 GB spare while VRAM
estimates already carry only a 15% margin. ColabFold tolerates an overshoot because
`colabfold/batch.py` enables unified memory (it pages over PCIe instead of failing); the
PyTorch notebooks do not, so an over-optimistic estimate there is a hard job failure.
Lower the slider if jobs start dying with OOM.

Citation: Mirdita et al., *ColabFold: making protein folding accessible to all*, Nature Methods (2022).

## Calibration ordering is MSA-depth aware (2026-07-26)

VRAM has two axes, and the scheduler could only see one. Pair/triangle activations
scale ~`O(N_tok^2)` and the MSA representation ~`O(N_seq x N_tok)`, but
`count_job_tokens()` sums residue lengths and nothing else, so MSA depth never entered
either the ordering or the estimate. Jobs were sorted on tokens alone, which means a
short chain with a deep alignment could be scheduled *after* a long chain with a shallow
one -- and every estimate that follows is extrapolated from a calibration measurement
that was never the worst case.

Ordering now ranks on both:

```python
cost = tokens**2 + 0.5 * msa_depth * tokens     # ordering key only
```

`count_job_msa_depth()` reads `individual/<chain>.a3m` from the MSA notebook's output
(the `paired/` files are query-only, so counting those would always return 1) and falls
back to 0 -- token-only ordering -- when MSAs come from the online server, where depth
cannot be known before the run. Depth is now printed next to the token count.

**The estimate formula is deliberately unchanged.** A single calibration job is one data
point, and a real two-term model needs two coefficients; the 0.5 above is a shape
assumption, not a fitted constant. Confining it to ordering is what makes it safe --
sorting only needs the ranking to be right. Fixing the estimate itself needs
`(tokens, depth, peak VRAM)` logged across several real batches first.

Worked example of the case this prevents: a 150-token chain with a 5000-sequence
alignment now outranks a 600-token complex with 20 sequences (cost 397,500 vs 366,000),
where the token-only key had it exactly backwards.
