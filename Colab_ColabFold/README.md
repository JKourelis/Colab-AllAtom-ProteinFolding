# ColabFold (AlphaFold2) Colab notebook

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JKourelis/Colab-AllAtom-ProteinFolding/blob/master/Colab_ColabFold/ColabFold.ipynb)

Predict protein monomers and protein complexes in Google Colab using **ColabFold** (AlphaFold2 and AlphaFold-Multimer v3, MIT licence). Non-protein chains (ligands, ions, DNA, RNA) and modifications are skipped with a warning.

## Quick start

1. Open the notebook in Colab and choose any GPU runtime (T4 15 GB or larger).
2. Run **Cell 1** to upload your CSV, mount Google Drive, and optionally set `msa_folder`.
3. Click **Runtime > Run after** to install ColabFold, fold your batch, and export results.

## Capabilities and defaults

- **Zero kernel restart**: installs `colabfold[alphafold-minus-jax]` onto Colab's pre-installed GPU JAX with the official TensorFlow shared-library fix.
- **Zipped XLA compile cache**: saves and restores the JAX compile cache on Google Drive (2 GB cap) to avoid 30–55% recompilation overhead across sessions.
- **Single-load directory batching**: invokes `colabfold_batch` once per input group with optional `msa_depth_cap` (`none` to `2048`).
- **MSA reuse and interface scoring**: resolves sequences per chain via `msa_manifest.json` with a pre-flight summary and runs single-pass `ipSAE_batch` (`ipsae_png = False` by default).

## GPU support

| GPU | VRAM | Support |
|---|---|---|
| T4 | 15 GB | Yes |
| L4 | 24 GB | Yes |
| A100 | 40 GB or 80 GB | Yes |
| H100 | 80 GB | Yes |
| G4 (Blackwell) | 96 GB | Yes |

## Citation

- **These notebooks**: Kourelis, J., Bentham, A., & Bozkurt, T. (2026). Computational biology for plant immunity: from structure prediction and protein–protein interactions to bioengineered disease resistance. *New Phytologist*. https://doi.org/10.1111/nph.71772
- **Tool**: Mirdita, M., *et al.* (2022). ColabFold: making protein folding accessible to all. *Nature Methods*, 19(6), 679–682. Jumper, J., *et al.* (2021). *Nature*, 596, 583–589. Evans, R., *et al.* (2021). *bioRxiv*, https://doi.org/10.1101/2021.10.04.463034
