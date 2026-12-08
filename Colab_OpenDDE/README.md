# OpenDDE Colab notebook

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JKourelis/Colab-AllAtom-ProteinFolding/blob/master/Colab_OpenDDE/OpenDDE.ipynb)

Predict all-atom structures in Google Colab using Aureka Research's **OpenDDE** (`opendde_v1` general checkpoint and `opendde_abag` antibody-antigen checkpoint, Apache 2.0).

## Quick start

1. Open the notebook in Colab and choose an L4 (24 GB), A100 (40–80 GB), H100 (80 GB), or G4 (96 GB) GPU.
2. Run **Cell 1** to upload your CSV, mount Google Drive, and optionally set `msa_folder`.
3. Click **Runtime > Run after** to install OpenDDE, fold all jobs in one batch, and export results.

## Capabilities and defaults

- **Persistent multi-entry batching**: groups compatible jobs into one JSON so weights load once per batch, and optionally splits small-complex batches across two workers on 80–96 GB GPUs.
- **Live kernel probing and opt-in acceleration**: probes cuEquivariance kernels at install time and offers opt-in `uplifting-biomolecular-modeling` acceleration on A100, H100, and H200 GPUs.
- **MSA reuse and batch controls**: resolves alignments per chain via `msa_manifest.json`, supports `msa_depth_cap` (`none` to `2048`), and includes optional complexes-only `autopurge` (`False` by default).
- **Interface scoring**: runs single-pass `ipSAE_batch` (`ipsae_png = False` by default).

## GPU support

| GPU | VRAM | Support |
|---|---|---|
| T4 | 15 GB | No (requires compute capability `>= 8.0`) |
| L4 | 24 GB | Small complexes |
| A100 | 40 GB or 80 GB | Yes (with opt-in `uplifting`) |
| H100 | 80 GB | Yes (with opt-in `uplifting`) |
| G4 (Blackwell) | 96 GB | Yes |

## Citation

- **These notebooks**: Kourelis, J., Bentham, A., & Bozkurt, T. (2026). Computational biology for plant immunity: from structure prediction and protein–protein interactions to bioengineered disease resistance. *New Phytologist*. https://doi.org/10.1111/nph.71772
- **Tool**: Aureka Research (2026). OpenDDE: Open-Source All-Atom Biomolecular Structure Prediction. https://github.com/aurekaresearch/OpenDDE
