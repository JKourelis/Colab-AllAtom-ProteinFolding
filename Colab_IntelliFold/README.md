# IntelliFold-2 (v2.0.4 JAX engine) Colab notebook

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JKourelis/Colab-AllAtom-ProteinFolding/blob/master/Colab_IntelliFold/IntelliFold.ipynb)

Predict all-atom biomolecular structures in Google Colab using **IntelliFold-2 (`2.0.4`, Apache 2.0)** running on Google DeepMind's AlphaFold 3 JAX inference engine.

## Quick start

1. Open the notebook in Colab and choose a GPU runtime (L4 24 GB or larger recommended; T4 15 GB handles small targets).
2. Run **Cell 1** to upload your CSV, mount Google Drive, and optionally set `msa_folder`.
3. Click **Runtime > Run after** to build the JAX engine, fold all jobs in one batch, and export results.

## Capabilities and defaults

- **Directory-level JAX batching**: passes all AlphaFold 3 JSONs in one directory to `intellifold predict` so weights load once per batch, and persists the zipped JAX compile cache on Drive.
- **Optional physical steering**: enable `enable_steering` in **Cell 4** (`--steering`) to improve small-molecule PoseBusters validity (~72% to ~93%).
- **MSA reuse and online search**: resolves sequences per chain via `msa_manifest.json` and queries the ColabFold API (deduplicated per unique sequence) when pre-computed alignments are absent.
- **Interface scoring**: runs single-pass `ipSAE_batch` across completed AlphaFold 3 outputs (`ipsae_png = False` by default).

## GPU support

| GPU | VRAM | Support |
|---|---|---|
| T4 | 15 GB | Small targets |
| L4 | 24 GB | Yes |
| A100 | 40 GB or 80 GB | Yes |
| H100 | 80 GB | Yes |
| G4 (Blackwell) | 96 GB | Yes |

## Citation

- **These notebooks**: Kourelis, J., Bentham, A., & Bozkurt, T. (2026). Computational biology for plant immunity: from structure prediction and protein–protein interactions to bioengineered disease resistance. *New Phytologist*. https://doi.org/10.1111/nph.71772
- **Tool**: Qiao, L., Yan, H., Liu, G., Guo, G., & Sun, S. (2026). IntelliFold-2: Surpassing AlphaFold 3 via Architectural Refinement and Structural Consistency. *bioRxiv*. https://doi.org/10.64898/2026.02.09.704787
