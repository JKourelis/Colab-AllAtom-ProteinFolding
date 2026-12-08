# MSA pre-computation Colab notebook (CPU-only)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JKourelis/Colab-AllAtom-ProteinFolding/blob/master/Colab_MSA/MSA.ipynb)

Build and update a reusable Google Drive multiple sequence alignment (MSA) library for all eight folding notebooks. **No GPU is required.**

## Quick start

1. Open the notebook in Colab on a standard CPU runtime.
2. Run **Cell 1** to upload your CSV and mount Google Drive (`MSA_Results`).
3. Click **Runtime > Run after** to search new unique sequences and update `msa_manifest.json`.
4. Paste `/content/drive/MyDrive/MSA_Results` into `msa_folder` in **Cell 1** of any folding notebook.

## Capabilities and defaults

- **Accumulating library (`msa_manifest.json`)**: indexes each unique protein sequence by SHA-256 so existing alignments are reused across new CSVs and job renames (`refresh_existing = False` preserves earlier timestamps).
- **Complete and resilient fetching**: extracts and merges all `.a3m` files returned by the ColabFold API, strips NUL bytes and ragged rows, and retries failed fetches across three exponential-backoff rounds (10 s, 20 s, 40 s).
- **Optional pairing and templates**: supports `none` (query-only paired stubs), `greedy`, or `complete` NCBI TaxID pairing, plus optional concurrent AFDB and PDB template downloads (~2–5 s per shallow chain; cached on re-runs).

## Output layout

```
MSA_Results/
├── msa_manifest.json
├── individual/
│   ├── proteinA.a3m
│   └── proteinB.a3m
├── paired/
│   ├── Complex1_proteinA_paired.a3m
│   └── Complex1_proteinB_paired.a3m
└── templates/              # Optional
```

## Citation

- **These notebooks**: Kourelis, J., Bentham, A., & Bozkurt, T. (2026). Computational biology for plant immunity: from structure prediction and protein–protein interactions to bioengineered disease resistance. *New Phytologist*. https://doi.org/10.1111/nph.71772
- **Tool**: Mirdita, M., *et al.* (2022). ColabFold: making protein folding accessible to all. *Nature Methods*, 19(6), 679–682.
