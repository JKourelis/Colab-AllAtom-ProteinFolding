# Batch biomolecular structure prediction in Google Colab

Predict structures for proteins, protein complexes, nucleic acids, and small-molecule ligands in Google Colab from one CSV file. Every notebook runs hands-free with zero kernel restarts, saves zipped predictions to Google Drive, and scores protein interfaces with [`ipSAE_batch`](https://github.com/JKourelis/ipSAE_batch).

> **Citation**: Kourelis, J., Bentham, A., & Bozkurt, T. (2026). Computational biology for plant immunity: from structure prediction and protein–protein interactions to bioengineered disease resistance. *New Phytologist*. https://doi.org/10.1111/nph.71772

## Choose a notebook

All eight folding notebooks accept the same CSV input format.

| Tool | Class | Open in Colab | Minimum GPU | When to use it |
|---|---|---|---|---|
| [**Boltz-2**](https://github.com/jwohlwend/boltz) (`2.2.1`) | All-atom | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JKourelis/Colab-AllAtom-ProteinFolding/blob/master/Colab_Boltz2/Boltz2.ipynb) | T4 (15 GB) | Protein-ligand complexes and small-molecule binding affinity (MIT licence) |
| [**Chai-1**](https://github.com/chaidiscovery/chai-lab) (`0.6.1`) | All-atom | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JKourelis/Colab-AllAtom-ProteinFolding/blob/master/Colab_Chai1/Chai1.ipynb) | L4 (24 GB) | Strong single-sequence folding using ESM-2 embeddings |
| [**ESMFold2**](https://github.com/Biohub/esm) (`3.5.0`) | All-atom | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JKourelis/Colab-AllAtom-ProteinFolding/blob/master/Colab_ESMFold2/ESMFold2.ipynb) | L4 (24 GB) | High-throughput single-sequence folding (`ESMFold2-Fast`) or MSA-guided folding (`ESMFold2`) |
| [**IntelliFold-2**](https://github.com/IntelliGen-AI/IntelliFold) (`2.0.4`) | All-atom | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JKourelis/Colab-AllAtom-ProteinFolding/blob/master/Colab_IntelliFold/IntelliFold.ipynb) | T4 (15 GB) | AlphaFold 3 JAX inference with optional physical ligand steering (`--steering`) |
| [**OpenDDE**](https://github.com/aurekaresearch/OpenDDE) | All-atom | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JKourelis/Colab-AllAtom-ProteinFolding/blob/master/Colab_OpenDDE/OpenDDE.ipynb) | L4 (24 GB) | General all-atom (`opendde_v1`) and antibody-antigen (`opendde_abag`) predictions |
| [**OpenFold3**](https://github.com/aqlaboratory/openfold-3) (`0.5.1`) | All-atom | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JKourelis/Colab-AllAtom-ProteinFolding/blob/master/Colab_OpenFold3/OpenFold3.ipynb) | A100 (40 GB) | Open-source AlphaFold 3 reproduction with full multi-seed CIF and PDB export |
| [**Protenix-v2**](https://github.com/bytedance/Protenix) (`2.0.0`) | All-atom | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JKourelis/Colab-AllAtom-ProteinFolding/blob/master/Colab_Protenix/Protenix.ipynb) | T4 (Mini) / L4 (v2) | High-accuracy protein complexes (`protenix-v2`, 464M) with optional GPU acceleration |
| [**ColabFold**](https://github.com/sokrypton/ColabFold) | Protein-only | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JKourelis/Colab-AllAtom-ProteinFolding/blob/master/Colab_ColabFold/ColabFold.ipynb) | T4 (15 GB) | AlphaFold2 and AF2-Multimer v3 for protein monomers and complexes (drops non-protein chains) |

### Optional: pre-compute alignments once (CPU-only)

Run this CPU-only notebook before folding if you plan to fold the same sequences across multiple tools or submit large batches (hundreds of jobs).

| Notebook | Runtime | Open in Colab | Purpose |
|---|---|---|---|
| **MSA pre-computation** | CPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JKourelis/Colab-AllAtom-ProteinFolding/blob/master/Colab_MSA/MSA.ipynb) | Searches each unique protein once and builds a reusable Google Drive library (`msa_manifest.json`) |

## Quick start

1. Download [`csv_template.csv`](csv_template.csv) and add one row per monomer or complex.
2. Open a folding notebook from **Choose a notebook** and select a GPU under **Runtime > Change runtime type**.
3. Run **Cell 1** to upload your CSV, mount Google Drive, and optionally point to a pre-computed `MSA_Results` folder.
4. Click **Runtime > Run after** to install the model, fold every job, score interfaces, and save zipped outputs to Drive.

## Choose a Colab GPU

| Colab GPU | VRAM | Boltz-2 | Chai-1 | ColabFold | ESMFold2 | IntelliFold-2 | OpenDDE | OpenFold3 | Protenix-v2 |
|---|---|---|---|---|---|---|---|---|---|
| T4 (free) | 15 GB | Yes | No (`bf16` required) | Yes | No (`>=20 GB` required) | Small targets | No | No (`>=32 GB` required) | Mini only |
| L4 | 24 GB | Yes | Yes | Yes | Yes | Yes | Small targets | No | Mini and small v2 |
| A100 | 40 GB | Yes | Yes | Yes | Yes | Yes | Yes | Short complexes | Yes |
| A100 | 80 GB | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| H100 | 80 GB | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| G4 (Blackwell) | 96 GB | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes |

H100 (80 GB HBM3, ~3.35 TB/s memory bandwidth) gives higher per-job throughput on typical batches because attention and diffusion layers are memory-bandwidth bound. G4 (96 GB GDDR7, ~1.8 TB/s) holds larger complexes above 2,000 tokens and allows two persistent workers on small-complex batches. On A100, H100, and G4 GPUs, Boltz-2, Chai-1, OpenDDE, and Protenix-v2 also offer opt-in [`uplifting-biomolecular-modeling`](https://github.com/anthropics/uplifting-biomolecular-modeling) acceleration (`optimization_mode = "auto"`), falling back cleanly to stock single-load batching on T4 and L4.

## Prepare your input CSV

Every row in [`csv_template.csv`](csv_template.csv) defines one prediction job and supports up to 10 (or more) sequence slots (`seq1` through `seq10`).

| Column | Required | Description |
|---|---|---|
| `jobname` | Yes | Unique job name |
| `seq{N}_name` | Yes (`seq1`) | Chain or ligand label |
| `seq{N}_type` | Yes (`seq1`) | `protein`, `dna`, `rna`, `ligand`, `ccd`, or `smiles` |
| `seq{N}` | Yes (`seq1`) | Sequence, three-letter CCD code (`ATP`, `NA`), or SMILES string |
| `seq{N}_copies` | No | Copy count for homo-oligomers (default `1`) |
| `seq{N}_mods` | No | Modifications as `CCD:POSITION` separated by semicolons (`SEP:8;TPO:12`) |
| `pocket_binder` | No | Binder chain label for pocket restraint |
| `pocket_contacts` | No | Contact residues as `CHAIN:RES` separated by semicolons (`A:10;A:15`) |
| `covalent_bonds` | No | Covalent bonds as `CHAIN1:RES1:ATOM1:CHAIN2:RES2:ATOM2` |

### Minimal CSV examples

```csv
jobname,seq1_name,seq1_type,seq1,seq1_copies,seq1_mods,seq2_name,seq2_type,seq2,seq2_copies,pocket_binder,pocket_contacts
Monomer,A,protein,MKTAYIAKQRQISFVK,1,,,,,,,
Homodimer,A,protein,MKTAYIAKQRQISFVK,2,,,,,,,
Heterodimer,A,protein,MKTAYIAK,1,,B,protein,MLKFSG,1,,
ProteinATP,A,protein,MKTAYIAK,1,,ATP,ligand,ATP,1,ATP,A:2;A:5
PhosphoProtein,A,protein,MKTAYIAKSFVK,1,SEP:9,,,,,,
```

<details>
<summary>Built-in chemical reference library (79 RDKit-validated entries)</summary>

- **Post-translational modifications (15)**: `SEP`, `TPO`, `PTR`, `MLY`, `ALY`, `HYP`, `M3L`, `MLZ`, `CSD`, `CSO`, `CGU`, `FME`, `NEP`, `HIC`, `CAS`
- **Ligands and cofactors (24)**: `ATP`, `ADP`, `AMP`, `GTP`, `GDP`, `GMP`, `CTP`, `CDP`, `UTP`, `UDP`, `NAD`, `NAP`, `FAD`, `FMN`, `HEM`, `SAH`, `SAM`, `COA`, `ACO`, `PLP`, `TPP`, `BTN`, `MTA`, `THM`
- **Ions (12)**: `MG`, `ZN`, `CA`, `FE`, `FE2`, `MN`, `CU`, `NI`, `CO`, `K`, `NA`, `CL`
- **Glycans (10)**: `NAG`, `BMA`, `MAN`, `FUC`, `GAL`, `GLC`, `SIA`, `FUL`, `XYS`, `ARA`
- **DNA modifications (8)**: `5CM`, `6OG`, `8OG`, `5HC`, `5FC`, `5CA`, `6MA`, `4MC`
- **RNA modifications (10)**: `PSU`, `5MC`, `M2G`, `M7G`, `1MA`, `5MU`, `OMC`, `OMG`, `2MA`, `I`

</details>

## Pre-compute alignments once (optional)

1. Open **MSA pre-computation** on a CPU runtime, upload your CSV in **Cell 1**, and click **Runtime > Run after**.
2. Wait for the notebook to search unique sequences, retry dropped API queries, and write `msa_manifest.json` inside your Google Drive `MSA_Results` folder.
3. In **Cell 1** of any folding notebook, enter `/content/drive/MyDrive/MSA_Results` in `msa_folder`.

Each folding notebook resolves sequences by SHA-256 hash per chain, prints a sub-second pre-flight reuse summary before fold 1, and reuses existing alignments even after job or chain renames.

## Automatic interface scoring (`ipSAE_batch`)

All eight folding notebooks run [`ipSAE_batch`](https://github.com/JKourelis/ipSAE_batch) once at the end of a batch to compute `ipSAE`, `ipTM`, `AlphaBridge`, `pDockQ`, `pDockQ2`, `PAE`, and contact probability alongside interactive HTML summary tables. PNG plot rendering (`ipsae_png`) defaults to `False` to save CPU time on large batches and can be enabled in **Cell 4**.

<table>
<tr>
<td width="50%"><b>A) Joint matrix plot</b></td>
<td width="50%"><b>B) Circular ribbon diagram</b></td>
</tr>
<tr>
<td><img src="https://github.com/JKourelis/ipSAE_batch/raw/main/images/example_model_matrix.png" width="100%"/></td>
<td><img src="https://github.com/JKourelis/ipSAE_batch/raw/main/images/example_model_ribbon.png" width="100%"/></td>
</tr>
<tr>
<td>Upper triangle: Predicted Merged Confidence (PMC) combining pLDDT and PAE. Lower triangle: contact probability derived from PAE and inter-residue distance. Chain boundaries appear as gaps and ▼ marks the N-terminus direction.</td>
<td>Circular diagram of protein chains and interface regions. Coloured arcs mark confident interface contacts and grey arcs mark contacts below the PAE threshold.</td>
</tr>
</table>

For standalone scoring of existing structure folders, open the [ipSAE_batch Colab](https://colab.research.google.com/github/JKourelis/ipSAE_batch/blob/main/ipSAE_batch_colab.ipynb).

## Citations and licences

If you use these notebooks, cite this repository and the tools you ran:

- **These notebooks and `ipSAE_batch`**: Kourelis, J., Bentham, A., & Bozkurt, T. (2026). Computational biology for plant immunity: from structure prediction and protein–protein interactions to bioengineered disease resistance. *New Phytologist*. https://doi.org/10.1111/nph.71772
- **Boltz-2**: Passaro, S., Corso, G., Wohlwend, J., *et al.* (2025). Boltz-2: Towards Accurate and Efficient Binding Affinity Prediction. *bioRxiv*. https://doi.org/10.1101/2025.06.14.659707
- **Chai-1**: Chai Discovery Team (2024). Chai-1: Decoding the molecular interactions of life. *bioRxiv*. https://doi.org/10.1101/2024.10.10.615955
- **ColabFold, AlphaFold2, and AlphaFold-Multimer**: Mirdita, M., *et al.* (2022), *Nature Methods*, 19(6), 679–682; Jumper, J., *et al.* (2021), *Nature*, 596, 583–589; Evans, R., *et al.* (2021), *bioRxiv*, https://doi.org/10.1101/2021.10.04.463034
- **ESMFold2**: Biohub / EvolutionaryScale (2026). A world model of protein biology: ESMC, ESMFold2, and ESM Atlas. *bioRxiv*. https://doi.org/10.64898/2026.06.03.729735
- **IntelliFold-2**: Qiao, L., Yan, H., Liu, G., Guo, G., & Sun, S. (2026). IntelliFold-2: Surpassing AlphaFold 3 via Architectural Refinement and Structural Consistency. *bioRxiv*. https://doi.org/10.64898/2026.02.09.704787
- **OpenDDE**: Aureka Research (2026). OpenDDE: Open-Source All-Atom Biomolecular Structure Prediction. https://github.com/aurekaresearch/OpenDDE
- **OpenFold3**: The OpenFold3 Team (2025). OpenFold3: Open-Source Biomolecular Structure Prediction. *Zenodo*. https://doi.org/10.5281/zenodo.17485510
- **Protenix**: Zhang, Y., Gong, C., Zhang, H., *et al.* (2026). Protenix-v1: Toward High-Accuracy Open-Source Biomolecular Structure Prediction. *bioRxiv*. https://doi.org/10.64898/2026.02.05.703733
- **AlphaFold 3**: Abramson, J., *et al.* (2024). Accurate structure prediction of biomolecular interactions with AlphaFold 3. *Nature*, 630, 493–500.
- **Inference acceleration kits**: Anthropic (2026). `uplifting-biomolecular-modeling` (Apache 2.0). https://github.com/anthropics/uplifting-biomolecular-modeling
- **Interface scoring**: Dunbrack, R. L. (2025), https://doi.org/10.1101/2025.02.10.637595; Alvarez-Salmoral, D., *et al.* (2024), https://doi.org/10.1101/2024.10.23.619601

This repository is released under the Apache License 2.0 ([LICENSE](LICENSE)). Individual tools carry their own licences: Boltz-2 (MIT), Chai-1 (Chai Discovery Community Licence), ColabFold (MIT), ESMFold2 (Apache 2.0 code; Biohub model card terms for weights), IntelliFold-2 (Apache 2.0), OpenDDE (Apache 2.0), OpenFold3 (Apache 2.0), and Protenix-v2 (Apache 2.0).
