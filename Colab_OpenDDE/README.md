# OpenDDE — Colab Notebook

<!-- Colab badge link added after the notebook is uploaded to Google Drive (diff review pending). -->
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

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
