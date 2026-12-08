# ESMFold2 Colab notebook

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JKourelis/Colab-AllAtom-ProteinFolding/blob/master/Colab_ESMFold2/ESMFold2.ipynb)

Predict all-atom biomolecular structures in Google Colab using Biohub's **ESMFold2** (`biohub/ESMFold2-Fast` 24-layer single-sequence model and `biohub/ESMFold2` 48-layer model with optional MSA support), installed via `esm==3.5.0`.

## Quick start

1. Open the notebook in Colab and choose an L4 (24 GB), A100 (40–80 GB), H100 (80 GB), or G4 (96 GB) GPU.
2. Run **Cell 1** to upload your CSV, mount Google Drive, and optionally set `msa_folder`.
3. Click **Runtime > Run after** to install `esm==3.5.0`, fold all jobs in one persistent worker, and export results.

## Capabilities and defaults

- **Fast setup**: installs `esm==3.5.0` with its built-in Triton `fused` kernel backend and zero C++ compilation.
- **Persistent worker**: loads `ESMC-6B` and `ESMFold2` weights once per batch and folds proteins, DNA, RNA, CCD or SMILES ligands, modifications, and pocket restraints in-process.
- **Optional MSAs**: runs single-sequence by default (`ESMFold2-Fast`), or enables `use_msa_for_full` with `biohub/ESMFold2` to consume `msa_manifest.json` alignments or ColabFold searches.
- **Interface scoring**: writes AlphaFold 3-compatible confidence JSONs (`pae`, `atom_plddts`, `ptm`, `iptm`) so single-pass `ipSAE_batch` runs automatically (`ipsae_png = False` by default).

## GPU support

| GPU | VRAM | Support |
|---|---|---|
| T4 | 15 GB | No (`ESMC-6B` requires at least 20 GB VRAM and `bf16`) |
| L4 | 24 GB | Yes |
| A100 | 40 GB or 80 GB | Yes |
| H100 | 80 GB | Yes |
| G4 (Blackwell) | 96 GB | Yes |

## Citation

- **These notebooks**: Kourelis, J., Bentham, A., & Bozkurt, T. (2026). Computational biology for plant immunity: from structure prediction and protein–protein interactions to bioengineered disease resistance. *New Phytologist*. https://doi.org/10.1111/nph.71772
- **Tool**: Biohub / EvolutionaryScale (2026). A world model of protein biology: ESMC, ESMFold2, and ESM Atlas. *bioRxiv*. https://doi.org/10.64898/2026.06.03.729735
