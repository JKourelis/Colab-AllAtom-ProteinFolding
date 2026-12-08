# Chai-1 Colab notebook

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JKourelis/Colab-AllAtom-ProteinFolding/blob/master/Colab_Chai1/Chai1.ipynb)

Predict all-atom protein, nucleic-acid, and ligand structures in Google Colab using **Chai-1 (`0.6.1`, Chai Discovery Community Licence)**.

## Quick start

1. Open the notebook in Colab and choose an L4 (24 GB), A100 (40–80 GB), H100 (80 GB), or G4 (96 GB) GPU.
2. Run **Cell 1** to upload your CSV, mount Google Drive, and optionally set `msa_folder`.
3. Click **Runtime > Run after** to install Chai-1, fold all jobs in one persistent worker, and export results.

## Capabilities and defaults

- **Persistent worker**: loads ESM-2 and Chai-1 weights once per batch instead of starting a new process per job.
- **Automatic memory scaling**: disables `low_memory` CPU offloading automatically on GPUs with at least 75 GB VRAM (A100 80 GB, H100, G4).
- **Opt-in GPU acceleration**: supports `uplifting-biomolecular-modeling` modes on A100, H100, and H200 GPUs.
- **MSA reuse and interface scoring**: resolves alignments per chain via `msa_manifest.json` (converted to `.aligned.pqt`), exports PAE arrays, and runs single-pass `ipSAE_batch` (`ipsae_png = False` by default).

## GPU support

| GPU | VRAM | Support |
|---|---|---|
| T4 / V100 | 15–16 GB | No (`bf16` hardware required) |
| L4 | 24 GB | Yes (`low_memory = True`) |
| A100 | 40 GB | Yes (`low_memory = True`, opt-in `uplifting`) |
| A100 / H100 | 80 GB | Yes (`low_memory = False`, opt-in `uplifting`) |
| G4 (Blackwell) | 96 GB | Yes (`low_memory = False`) |

## Citation

- **These notebooks**: Kourelis, J., Bentham, A., & Bozkurt, T. (2026). Computational biology for plant immunity: from structure prediction and protein–protein interactions to bioengineered disease resistance. *New Phytologist*. https://doi.org/10.1111/nph.71772
- **Tool**: Chai Discovery Team (2024). Chai-1: Decoding the molecular interactions of life. *bioRxiv*. https://doi.org/10.1101/2024.10.10.615955
