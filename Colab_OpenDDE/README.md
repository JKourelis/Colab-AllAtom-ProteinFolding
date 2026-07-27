# OpenDDE — Colab Notebook

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1SJijOW90FFKoh9EfhhZNoM2ENsY_6BGS)

> ⚠️ **Untested on Colab.** This notebook was built by mirroring the Protenix notebook and validated offline (JSON/cell compile, CSV→JSON round-trip, stub-a3m MSA injection, CLI builder). The live Colab install, ~6 GB weight download, and GPU fold have **not** been run yet. Treat as experimental until verified on a Colab runtime.

Batch structure prediction with [OpenDDE](https://github.com/aurekaresearch/OpenDDE) v1.0.0 (Aureka Research, Apache-2.0), an all-atom AlphaFold3-class predictor. This notebook mirrors the Protenix notebook: the same AlphaFold-Server JSON input dialect, the same output layout, and the same MSA reuse, calibration-based parallel scheduler, ipSAE scoring, and complexes-only autopurge.

## Features

- AF3-class all-atom prediction (proteins, DNA, RNA, ligands via CCD + SMILES, ions, PTMs)
- Two models: **opendde_v1** (general) and **opendde_abag** (antibody-antigen, auto-downloaded on first use)
- **cu128** install (`torch 2.7.1+cu128`) runs on every Colab GPU incl. **G4 (Blackwell, sm_120)**
- Triangle kernels default to `auto` — cuEquivariance on sm_80+ (A100/H100/G4), torch on T4 (both exposed as params)
- Pre-computed MSA reuse (from the MSA Colab), **per-chain** with a single-sequence **stub-a3m** so OpenDDE's task-level MSA search never overwrites supplied paths
- Full PAE (Predicted Aligned Error) in every prediction (`--need_atom_confidence true`)
- Built-in [ipSAE_batch](https://github.com/JKourelis/ipSAE_batch) interface analysis (ipSAE, ipTM, AlphaBridge, pDockQ + plots) via the `protenix` backend
- Complexes-only autopurge (default OFF) and per-job Google Drive upload

## GPU Requirements

| Tokens | dtype / kernels | ~VRAM | Colab GPU |
|--------|-----------------|-------|-----------|
| ~500 (monomer/small) | bf16 + cueq | ~8–12 GB | L4 / A100 |
| ~800 | bf16 + cueq | ~20–30 GB | A100 40 GB |
| ~1400 (large complex) | bf16 + cueq | ~55–80 GB | A100 80 GB / H100 / G4 |

Notes: cuEquivariance kernels (`auto` on sm_80+) cut VRAM ~46% and run ~2.4× faster than torch kernels; torch kernels OOM at far lower token counts. The free **T4** (sm_75, no cuEquivariance) is only viable for very small inputs. Weights download is ~6 GB (`opendde.pt` + common; +2.6 GB if `opendde_abag` is selected).

## Quick Start

1. Read Cell 0 for the overview and CSV format
2. Run **Cell 1**: restart the runtime for a clean install (if needed)
3. Run **Cell 2**: upload CSV + connect Google Drive + resolve pre-computed MSAs
4. Run **Cell 3**: install OpenDDE (cu128), download weights (~6 GB), install ipSAE_batch
5. Run **Cell 4**: parse CSV → AlphaFold-Server JSON
6. Run **Cell 5**: configure model, sampling, kernels, MSA, autopurge, ipSAE
7. Run **Cell 6**: run predictions + ipSAE + Google Drive upload

See the [main README](../README.md) for CSV format documentation and examples.

## Pre-computed MSAs

To reuse MSAs pre-computed by the MSA Colab notebook:

1. Run the MSA Colab first (CPU runtime, no GPU needed)
2. In Cell 2, set `msa_folder` to the MSA output folder name (e.g., `MSA_Results`) — auto-downloaded/unzipped from Google Drive if needed
3. **Per-chain reuse**: each protein chain with a pre-computed MSA gets its `pairedMsaPath`/`unpairedMsaPath` injected. Any chain **without** one gets a single-sequence **stub a3m**, because `opendde pred`'s MSA search is task-level — a single path-less chain would otherwise trigger a search that overwrites the supplied paths.
4. If **no** chain in a job has a pre-computed MSA, that job falls back to OpenDDE's own online search.

When `msa_folder` is empty, Cell 5's `use_msa` controls online search as usual.

## PAE Output

Every prediction is run with `--need_atom_confidence true`, writing `*_full_data_sample_*.json` with the full PAE matrix (`token_pair_pae`) and `token_asym_id`. These are consumed by ipSAE_batch (via the `protenix` backend) and by the complexes-only autopurge. Output layout matches Protenix: `<out>/<name>/seed_<seed>/predictions/{*_sample_<r>.cif, *_summary_confidence_*, *_full_data_*}`.

## Performance Tips

- **Kernels**: leave `trimul_kernel`/`triatt_kernel` on `auto` — cuEquivariance is auto-selected on capable GPUs and is much lighter on VRAM.
- **dtype**: use `bf16` for large complexes; fp32 OOMs earlier.
- **Parallel scheduling**: jobs are sorted largest-first; the largest job calibrates VRAM to schedule the rest in parallel when memory allows.
- **MSA depth cap**: cap injected pre-computed MSAs (256–2048) to reduce memory on large inputs.

## Known Limitations

- CCD ligand codes require the `CCD_` prefix in the JSON — the CSV processor adds it automatically.
- Requires `torch 2.7.1+cu128` (kernel restart handles the swap from Colab's default torch).
- The T4 free tier lacks cuEquivariance (sm_75) and is limited to very small inputs.
- The ~88 GB search databases are **not** downloaded; supply pre-computed MSAs or use OpenDDE's online search.

## Citation

If you use this notebook, please cite:

**This notebook:**
```
Kourelis, J. (2026). Accessible batch biomolecular structure prediction
via Google Colab. [Manuscript in preparation]
```

**OpenDDE:**
```
Aureka Research (2026). OpenDDE: open-source all-atom biomolecular
structure prediction. https://github.com/aurekaresearch/OpenDDE
```

**Foundational work:**
```
Abramson, J., et al. (2024). Accurate structure prediction of
biomolecular interactions with AlphaFold 3. Nature, 630, 493-500.
```

**Interface analysis (ipSAE_batch):**
```
Dunbrack, R. L. (2025). ipSAE: A score for confident satisfactory
protein-protein interactions predicted by AlphaFold2 and AlphaFold3.
bioRxiv. https://doi.org/10.1101/2025.02.10.637595
```

## License

Apache License 2.0 — see [LICENSE](../LICENSE).

## Shared scheduler + ipSAE changes (2026-07-26)

Applied identically across all seven folding notebooks; investigated in
`Colab_ColabFold/README.md`, which carries the measurements.

- **Parallel scheduler could hang.** `try_launch_next()` is only reachable from the
  job-completion branch, so with nothing running and jobs still pending the main loop
  spun on `time.sleep(2)` forever and the sequential fallback below it was unreachable.
  Fixed with a stall guard that breaks out of the loop so the fallback runs.
- **`emergency` no longer equals `safe_limit`.** Launches are gated on VRAM *estimates*,
  so real usage grazing `safe_limit` latched the emergency stop and stranded every
  remaining job. Now `min(total*0.95, total-0.5)`, restoring the "VRAM > 95%" behaviour
  the parent `CLAUDE.md` documents.
- **ipSAE runs off the scheduler thread.** It is CPU-only and measured at 12-16 s per job;
  running it inline stopped the loop from launching pending jobs and left the GPU idle.
  ipSAE + zip + Drive upload now run on a worker (capped at 2 concurrent), joined by
  `_drain_post_jobs()` before the final batch pass.
- **`ipsae_png` now defaults to `False`** -- PNG rendering measured as ~75% of ipSAE's
  runtime. Flip it back on in Cell 5 when the plots are wanted.
- **`vram_limit` now defaults to `0.95`** (slider max), up from `0.85`. Because the
  emergency threshold had been a fixed `0.95 * total`, that default would have made it
  *equal* to `safe_limit` on every Colab GPU -- the same equality that stranded pending
  jobs -- so it is now derived from `safe_limit`
  (`min(total-0.25, max(safe_limit+0.5, total*0.97))`) and stays strictly above it at
  any slider position.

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

## Pre-computed MSAs are resolved by sequence, not by name (2026-07-27)

A 498-job run fell back to an online MSA search for **every single job** despite a
complete library on Drive. Root cause: the folding notebooks addressed the library by
*identity strings*, while the library is addressed by *sequence*.

- `find_precomputed_msas()` gated on `paired/{jobname}_{chainname}_paired.a3m` and
  returned `{}` — all-or-nothing — if any chain missed. Those files are written once per
  `(job, chain)` by whichever CSV the MSA notebook ran on, so a later fold CSV with
  different job names matched nothing.
- The gate was **inert**: `prepare_colabfold_msa()` used it purely as a presence check,
  then discarded its paths and resolved `individual/<chain>.a3m` itself. The run was
  blocked by a stub it never read — and that stub is query-only, carrying no homologs at
  all. All the depth lives in `individual/`.
- Worse, the gate masked a resolver that already handled copy suffixes, which is why the
  `AVR3ax2` homodimer (chains `AVR3a_1`/`AVR3a_2`) also missed.

Resolution is now per chain, in this order:

1. **sequence hash** — `msa_manifest.json` maps `sha256(seq.upper().strip())` to
   `individual/<file>.a3m`; immune to job renames, chain renames, copy counts and CSV
   regrouping;
2. **chain name** in `individual/`, with copy-suffix strip and punctuation-insensitive
   matching;
3. the job-scoped `paired/` stub, last resort.

A chain that resolves contributes its full alignment; one that does not contributes a
query-only row — what AF2 does for a homolog-free chain anyway. A job only searches
online when *no* chain resolves. Tools wanting a `pairedMsaPath` get a stub synthesized
from the resolved alignment rather than a pre-written job-scoped file.

**MSA pre-flight** now runs before the first fold, using the same resolver so it cannot
disagree with what happens:

```
MSA PRE-FLIGHT (498 jobs)
  reuse pre-computed : 494
  online search      :   4  (E00494, E00495, E00496, E00497)
  resolved by: hash 494
```

Measured at 0.02 s for 498 jobs, so it is unconditional. A wrong `msa_folder` is now a
two-second finding instead of hours of traffic against the public MSA server.

### Two defects found while fixing this

- **a3m NUL terminator.** ColabFold's MSA server ends its `.a3m` files with a `\x00`,
  which `parse_a3m` counted as sequence — so the last record of *every* library
  alignment came back one residue too long and `build_complex_a3m` emitted one
  mis-padded row in every complex alignment it built. Rows are now stripped and
  normalised to the query width, which also covers the ragged-row class already
  documented for OpenFold3.
- **Phase timings were overwritten, not accumulated.** `phase_times[phase] = ...` kept
  only a phase's last visit, which is how a job showing ~215 s of folding in ColabFold's
  own timestamps reported `Download_weights: 252.6s (98%)` for a download that took
  ~27 s. Now accumulated; totals sum to elapsed.
