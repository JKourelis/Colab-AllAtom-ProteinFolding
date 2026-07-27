# OpenFold3 — Colab Notebook

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1HeoAwO4XQStRK7Qq6dcUAstyULblukL1)

Batch structure prediction with [OpenFold3](https://github.com/aqlaboratory/openfold-3) v0.3.1 (preview), the OpenFold Consortium's open-source reimplementation of AlphaFold3.

## Features

- Open-source AF3 reimplementation with full training code
- Supports proteins, DNA, RNA, ligands (CCD + SMILES), and ions
- Configuration via runner YAML for advanced control (seeds, precision, kernels)
- MSA via ColabFold server
- cuEquivariance kernel acceleration (auto-detected)
- Built-in [ipSAE_batch](https://github.com/JKourelis/ipSAE_batch) interface analysis — ipSAE, ipTM, AlphaBridge, pDockQ scores + matrix plots, AlphaBridge-style ribbon diagrams, and interactive HTML comparisons. Also available as a [standalone Colab](https://colab.research.google.com/github/JKourelis/ipSAE_batch/blob/main/ipSAE_batch_colab.ipynb)

## GPU Requirements

**OpenFold3 requires minimum 32 GB VRAM. A100 is the minimum viable Colab GPU.**

| Colab GPU | VRAM | Compatible | Notes |
|-----------|------|------------|-------|
| T4 (free) | 15 GB | **No** | Insufficient VRAM |
| L4 (paid) | 24 GB | **No** | Insufficient VRAM |
| A100 (Pro) | 40 GB | Yes | Short/medium sequences |
| A100 80GB | 80 GB | Yes | Full capability |

## Quick Start

1. Read Cell 0 for overview and CSV format
2. Run Cell 1: Restart kernel (if needed)
3. Run Cell 2: Install OpenFold3 and dependencies
4. Run Cell 3: Initialize CSV processor
5. Run Cell 4: Upload CSV + connect Google Drive
6. Run Cell 5: Configure prediction settings
7. Run Cell 6: Run predictions + download results

See the [main README](../README.md) for CSV format documentation and examples.

## Performance Tips

**Parallel scheduling**: Jobs are automatically sorted largest-first for optimal calibration. The largest job calibrates VRAM usage, giving the most accurate per-token rate for parallel scheduling of remaining jobs.

## Known Limitations

- **Preview release** (v0.3.1) — active development, expect rough edges
- DeepSpeed evo attention disabled (requires CUTLASS source tree for JIT compilation)
- Template search disabled by default (IndexError bug, issue #101)
- Parallel jobs: MSA cache cleanup managed at batch level to prevent file collisions
- Requires `kalign2` and `hmmer` system packages (installed automatically)
- **Empty-MSA multimer crash** (see below)

## Known Bug: Empty-MSA Multimer Crash (UNRESOLVED)

Multimer jobs where one chain has **no MSA homologs** (e.g., pathogen effectors like Avr2 with no sequence database hits) can crash during MSA processing. The root cause is a column-count mismatch between the main and paired MSA arrays for that chain.

**When it happens:** ColabFold returns a query-only MSA for the no-homolog chain. The paired a3m and main a3m files can have different effective alignment widths after parsing. This mismatch propagates to two crash sites:

1. `crop_vstack_msa_arrays()` — `ValueError: Cannot concatenate along axis=0: number of columns must match`
2. `create_main()` — `TypeError: cannot compare unstructured voids of different length`

**When it does NOT happen:** If the complex has 3+ chains and at least 2 chains have homologs, the pairing pipeline has enough data to produce correctly-sized gap-filled MSAs for all chains (including the no-homolog chain). Example: `cf2_rcr3pim_avr2` (3 chains, 2 with homologs) succeeds while `rcr3_avr2` (2 chains, 1 with homologs) fails despite sharing the same Avr2 chain.

**Status:** No fix currently applied. A proper fix requires upstream patches to normalize paired MSA column counts after parsing. This is an OpenFold3 bug (no GitHub issue filed yet as of Feb 2026).

## Citation

If you use this notebook, please cite:

**This notebook:**
```
Kourelis, J. (2026). Accessible batch biomolecular structure prediction
via Google Colab. [Manuscript in preparation]
```

**OpenFold3:**
```
The OpenFold3 Team (2025). OpenFold3-preview (v0.2.0). Zenodo.
https://doi.org/10.5281/zenodo.17485510
```

**Foundational work:**
```
Abramson, J., et al. (2024). Accurate structure prediction of
biomolecular interactions with AlphaFold 3. Nature, 630, 493-500.

Ahdritz, G., Bouatta, N., et al. (2024). OpenFold: Retraining
AlphaFold2 yields new insights into its learning mechanisms and
capacity for generalization. Nature Methods, 21(8), 1514-1524.
```

**Interface analysis (ipSAE_batch):**
```
Dunbrack, R. L. (2025). ipSAE: A score for confident satisfactory
protein-protein interactions predicted by AlphaFold2 and AlphaFold3.
bioRxiv. https://doi.org/10.1101/2025.02.10.637595

Alvarez-Salmoral, D., et al. (2024). AlphaBridge: tools for the
analysis of predicted biomolecular complexes. bioRxiv.
https://doi.org/10.1101/2024.10.23.619601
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
