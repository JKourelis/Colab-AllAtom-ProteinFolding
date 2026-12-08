# Protenix-v2 Colab notebook

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JKourelis/Colab-AllAtom-ProteinFolding/blob/master/Colab_Protenix/Protenix.ipynb)

Predict all-atom biomolecular structures in Google Colab using ByteDance's **Protenix-v2 (`2.0.0`, Apache 2.0)**, including `protenix-v2` (464M), `protenix_base_default_v1.0.0`, and `protenix_mini_default_v1.0.0`.

## Quick start

1. Open the notebook in Colab and choose a GPU runtime (L4, A100, H100, or G4 for `protenix-v2`; T4 for `protenix_mini`).
2. Run **Cell 1** to upload your CSV, mount Google Drive, and optionally set `msa_folder`.
3. Click **Runtime > Run after** to install Protenix-v2, fold all jobs in one batch, and export results.

## Capabilities and defaults

- **Persistent multi-entry batching**: groups compatible jobs into one JSON so weights load once per batch (eliminating ~27 s of CPU initialisation per job) and optionally splits small-complex batches across two workers on 80–96 GB GPUs.
- **GPU acceleration**: probes cuEquivariance kernels at install time, precompiles `fast_layernorm` with Blackwell `sm_120` support, includes upstream C-terminal carboxylate geometry repair, and offers opt-in `uplifting-biomolecular-modeling` modes (`exact`, `fast`, `big`) on A100, H100, H200, B200, and G4 GPUs.
- **MSA reuse and batch controls**: resolves alignments per chain via `msa_manifest.json`, supports `msa_depth_cap` (`none` to `2048`), and includes optional complexes-only `autopurge` (`False` by default).
- **Interface scoring**: runs single-pass `ipSAE_batch` (`ipsae_png = False` by default).

## GPU support

| GPU | VRAM | Supported models |
|---|---|---|
| T4 | 15 GB | `protenix_mini_default_v1.0.0` (`fp32`) |
| L4 | 24 GB | `protenix_mini` and small `protenix-v2` |
| A100 | 40 GB or 80 GB | All models (with opt-in `uplifting`) |
| H100 | 80 GB | All models (with opt-in `uplifting`) |
| G4 (Blackwell) | 96 GB | All models (with opt-in `uplifting` `sm_120` guard) |

## Citation

- **These notebooks**: Kourelis, J., Bentham, A., & Bozkurt, T. (2026). Computational biology for plant immunity: from structure prediction and protein–protein interactions to bioengineered disease resistance. *New Phytologist*. https://doi.org/10.1111/nph.71772
- **Tool**: Zhang, Y., Gong, C., Zhang, H., *et al.* (2026). Protenix-v1: Toward High-Accuracy Open-Source Biomolecular Structure Prediction. *bioRxiv*. https://doi.org/10.64898/2026.02.05.703733
