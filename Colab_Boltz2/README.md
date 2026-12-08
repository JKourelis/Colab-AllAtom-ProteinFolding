# Boltz-2 Colab notebook

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JKourelis/Colab-AllAtom-ProteinFolding/blob/master/Colab_Boltz2/Boltz2.ipynb)

Predict all-atom structures and small-molecule binding affinities in Google Colab using **Boltz-2 (`2.2.1`, MIT licence)**.

## Quick start

1. Open the notebook in Colab and choose a GPU runtime (T4 15 GB or larger).
2. Run **Cell 1** to upload your CSV, mount Google Drive, and optionally set `msa_folder`.
3. Click **Runtime > Run after** to install Boltz-2, validate jobs, fold your batch, and export results.

## Capabilities and defaults

- **Single-load batching**: writes all job YAMLs into one directory so Boltz-2 loads weights once per batch.
- **Binding affinity**: enable `predict_affinity` in **Cell 4** to add a YAML `properties` affinity target for single-copy ligands.
- **GPU acceleration**: probes cuEquivariance kernels at install time with split fallback so `triangle_attention` stays accelerated, and offers opt-in `uplifting` acceleration on A100, H100, and H200 GPUs.
- **MSA reuse and scoring**: resolves alignments per chain from `msa_manifest.json` (converting paired MSAs to Boltz-2 CSV format) and runs single-pass `ipSAE_batch` (`ipsae_png = False` by default).

## GPU support

| GPU | VRAM | Support |
|---|---|---|
| T4 | 15 GB | Yes (small complexes) |
| L4 | 24 GB | Yes |
| A100 | 40 GB or 80 GB | Yes (with opt-in `uplifting`) |
| H100 | 80 GB | Yes (with opt-in `uplifting`) |
| G4 (Blackwell) | 96 GB | Yes |

## Citation

- **These notebooks**: Kourelis, J., Bentham, A., & Bozkurt, T. (2026). Computational biology for plant immunity: from structure prediction and protein–protein interactions to bioengineered disease resistance. *New Phytologist*. https://doi.org/10.1111/nph.71772
- **Tool**: Passaro, S., Corso, G., Wohlwend, J., *et al.* (2025). Boltz-2: Towards Accurate and Efficient Binding Affinity Prediction. *bioRxiv*. https://doi.org/10.1101/2025.06.14.659707
