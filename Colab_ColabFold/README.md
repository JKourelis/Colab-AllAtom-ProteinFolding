# Colab_ColabFold

Google Colab notebook running **ColabFold** (`colabfold_batch`, AlphaFold2 / AF2-multimer)
on the shared 7-cell house template with calibration-based parallel GPU multiloading.

- **Cell 0** header; **Cell 1** kernel restart; **Cell 2** upload CSV + Google Drive;
  **Cell 3** install `colabfold[alphafold]==1.6.1` + JAX (cuda12; cuda13 on Blackwell) + ipSAE_batch;
  **Cell 4** CSV -> FASTA processor (protein-only; complex = colon-joined chains);
  **Cell 5** ColabFold + MSA + ipSAE params; **Cell 6** calibration-based parallel run + ipSAE + Drive upload.
- **MSA**: reuses the same pre-computed MSA folder as the Protenix/Chai notebooks (run-once-reuse);
  otherwise ColabFold runs its own MMseqs2 (MSA server) search. `use_msa=False` folds single-sequence.
- **Interface scoring**: ipSAE_batch with `--backend colabfold`.
- **No autopurge** (per project decision).

Built by transforming the Chai1 notebook (shared upload cell + calibration scheduler reused verbatim).

Citation: Mirdita et al., *ColabFold: making protein folding accessible to all*, Nature Methods (2022).
