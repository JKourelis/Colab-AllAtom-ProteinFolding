# OpenFold3 (v0.5.1) Colab notebook

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JKourelis/Colab-AllAtom-ProteinFolding/blob/master/Colab_OpenFold3/OpenFold3.ipynb)

Predict all-atom biomolecular structures in Google Colab using **OpenFold3 (`0.5.1`, Apache 2.0)**.

## Quick start

1. Open the notebook in Colab and choose an A100 (40–80 GB), H100 (80 GB), or G4 (96 GB) GPU.
2. Run **Cell 1** to upload your CSV, mount Google Drive, and optionally set `msa_folder`.
3. Click **Runtime > Run after** to install OpenFold3, fold all queries in one batch, and export results.

## Capabilities and defaults

- **Multi-query batching**: places all jobs in one `InferenceQuerySet` JSON so weights load once and ColabFold MSA caches persist across queries.
- **Live cuEquivariance check and MSA guards**: probes cuEquivariance kernels on CUDA at install time, applies an empty-MSA `np.int64` dtype guard for zero-homolog chains, and sanitises alignments into separate main and paired paths.
- **Complete output export**: archives all model seeds and both `.cif` and `.pdb` structures, and runs single-pass `ipSAE_batch` when `structure_format = "cif"` (`ipsae_png = False` by default).
- **MSA reuse**: resolves sequences per chain via `msa_manifest.json` with a pre-flight summary before fold 1.

## GPU support

| GPU | VRAM | Support |
|---|---|---|
| T4 / L4 | 15–24 GB | No (requires at least 32 GB VRAM) |
| A100 | 40 GB | Short complexes |
| A100 / H100 | 80 GB | Yes |
| G4 (Blackwell) | 96 GB | Yes |

## Citation

- **These notebooks**: Kourelis, J., Bentham, A., & Bozkurt, T. (2026). Computational biology for plant immunity: from structure prediction and protein–protein interactions to bioengineered disease resistance. *New Phytologist*. https://doi.org/10.1111/nph.71772
- **Tool**: The OpenFold3 Team (2025). OpenFold3: Open-Source Biomolecular Structure Prediction. *Zenodo*. https://doi.org/10.5281/zenodo.17485510
