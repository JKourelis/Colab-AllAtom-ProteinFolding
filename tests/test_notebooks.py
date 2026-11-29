"""Automated verification suite for all nine Colab notebooks, ten READMEs, and shared libraries."""

from __future__ import annotations

import ast
import json
import os
import re
import sys
import warnings
import zipfile
from pathlib import Path

import nbformat
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.lib.colab_runtime import (
    _MSA_INDEX_CACHE,
    convert_a3m_to_boltz_csv,
    estimate_vram_gib,
    find_precomputed_msas_for_job,
    maybe_autopurge_complex,
    plan_worker_count,
    preflight_msa_summary,
    resolve_msa_root,
    restore_zipped_cache,
    run_process_with_timeout,
    sanitize_a3m_text,
    save_zipped_cache,
    sort_jobs_depth_aware,
    truncate_a3m_text,
)
from scripts.lib.csv_processor import (
    UnifiedCSVProcessor,
    is_likely_smiles,
    sequence_sha256,
    to_boltz2_yaml,
    to_chai1_fasta,
    to_esmfold2_spec,
    to_intellifold_af3_json,
    to_openfold3_query,
    to_protenix_json_entry,
)
from scripts.lib.reference_data import EMBEDDED_REFERENCE_CSV

NOTEBOOKS = [
    "Colab_Boltz2/Boltz2.ipynb",
    "Colab_Chai1/Chai1.ipynb",
    "Colab_ColabFold/ColabFold.ipynb",
    "Colab_ESMFold2/ESMFold2.ipynb",
    "Colab_IntelliFold/IntelliFold.ipynb",
    "Colab_MSA/MSA.ipynb",
    "Colab_OpenDDE/OpenDDE.ipynb",
    "Colab_OpenFold3/OpenFold3.ipynb",
    "Colab_Protenix/Protenix.ipynb",
]

READMES = [
    "README.md",
    "Colab_Boltz2/README.md",
    "Colab_Chai1/README.md",
    "Colab_ColabFold/README.md",
    "Colab_ESMFold2/README.md",
    "Colab_IntelliFold/README.md",
    "Colab_MSA/README.md",
    "Colab_OpenDDE/README.md",
    "Colab_OpenFold3/README.md",
    "Colab_Protenix/README.md",
]

FORBIDDEN_SUBSTRINGS = [
    "os.kill(os.getpid()",
    "sitecustomize.py",
    "THREE-LAYER DEFENSE",
    "GPU_FIXED",
    "chr(0x1f4e7)",
    "triangle_attention_update",
    "--predict_affinity",
    "rcr3_avr2",
    "cf2_rcr3pim_avr2",
    "cf4_avr4",
    "PRIVATE / not for public release",
    "not for public release",
    "local pipeline behavior",
    "colab.research.google.com/drive/",
    "\u2014",  # em dash
]

README_BANNED_PATTERNS = [
    r"\bleverage\b",
    r"\bseamlessly\b",
    r"\brobust\b",
    r"\bcomprehensive\b",
    r"\bdemocratis",
    r"\bstate-of-the-art\b",
    r"\bcutting-edge\b",
    r"\bsimply\b",
    r"\beasily\b",
    r"\be\.g\.",
    r"\bi\.e\.",
    r"\betc\.",
    r"\band/or\b",
    r"\bnote that\b",
]


@pytest.mark.parametrize("rel_path", NOTEBOOKS)
def test_notebook_structure_syntax_and_hygiene(rel_path: str) -> None:
    nb_path = REPO_ROOT / rel_path
    assert nb_path.is_file(), f"Missing notebook: {rel_path}"
    nb = nbformat.read(nb_path, as_version=4)
    assert len(nb.cells) == 6, f"{rel_path} should have 6 cells, got {len(nb.cells)}"
    assert nb.cells[0].cell_type == "markdown"

    full_text = []
    for idx, cell in enumerate(nb.cells):
        src = cell.source
        full_text.append(src)
        if cell.cell_type == "code":
            with warnings.catch_warnings():
                warnings.simplefilter("error", SyntaxWarning)
                ast.parse(src, filename=f"{rel_path}:cell_{idx}")

    joined = "\n".join(full_text)
    for bad in FORBIDDEN_SUBSTRINGS:
        assert bad not in joined, f"Forbidden token {bad!r} found in {rel_path}"


@pytest.mark.parametrize("rel_path", READMES)
def test_readme_style_hygiene_and_links(rel_path: str) -> None:
    path = REPO_ROOT / rel_path
    assert path.is_file(), f"Missing README: {rel_path}"
    txt = path.read_text(encoding="utf-8")
    for bad in FORBIDDEN_SUBSTRINGS:
        assert bad not in txt, f"Forbidden token {bad!r} found in {rel_path}"
    assert "colab.research.google.com/github/JKourelis/Colab-AllAtom-ProteinFolding/blob/master/" in txt
    for pat in README_BANNED_PATTERNS:
        assert not re.search(pat, txt, flags=re.IGNORECASE), f"Style-banned pattern {pat!r} found in {rel_path}"


def test_root_readme_lists_all_nine_notebooks() -> None:
    txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for rel in NOTEBOOKS:
        assert rel in txt, f"Root README missing Colab link for {rel}"


def test_claude_artifacts_removed() -> None:
    for dead in (
        "CLAUDE.md",
        "REFERENCE_MEMORY",
        "memory",
        "integrate_msa_support.py",
        ".Rhistory",
        "Colab_Boltz2/Boltz2.ipynb.backup",
        "Colab_Chai1/Chai1.ipynb.backup",
        "Colab_IntelliFold/IntelliFold.ipynb.backup",
        "Colab_OpenFold3/OpenFold3.ipynb.backup",
        "Colab_Protenix/Protenix.ipynb.backup",
    ):
        assert not (REPO_ROOT / dead).exists(), f"Stale artifact still present: {dead}"


def test_reference_data_preserves_sodium_and_counts() -> None:
    proc = UnifiedCSVProcessor(EMBEDDED_REFERENCE_CSV)
    assert len(proc.all_ccd_codes) == 79
    assert "NA" in proc.ion_lookup
    assert proc.ion_lookup["NA"]["smiles"] == "[Na+]"
    assert len(proc.ion_lookup) == 12
    assert len(proc.ligand_lookup) == 24
    assert len(proc.ptm_lookup) == 15
    for code in ("GTP", "GDP", "GMP", "TPP", "THM", "SAM", "HEM"):
        smi = proc.ligand_lookup[code]["smiles"]
        assert smi and "|6|" not in smi
    assert "." not in proc.ligand_lookup["GTP"]["smiles"]
    assert "s" in proc.ligand_lookup["TPP"]["smiles"].lower()
    assert "[S+]" in proc.ligand_lookup["SAM"]["smiles"]


def test_smiles_vs_ccd_classification() -> None:
    proc = UnifiedCSVProcessor(EMBEDDED_REFERENCE_CSV)
    assert not is_likely_smiles("ATP", proc.all_ccd_codes)
    assert not is_likely_smiles("NA", proc.all_ccd_codes)
    assert not is_likely_smiles("LIG1", proc.all_ccd_codes)
    assert is_likely_smiles("CCO", proc.all_ccd_codes)
    assert is_likely_smiles("c1ccccc1", proc.all_ccd_codes)
    assert is_likely_smiles("CC(=O)O", proc.all_ccd_codes)


def test_csv_parsing_and_all_converters(tmp_path: Path) -> None:
    csv_text = "\n".join([
        "jobname,seq1_name,seq1_type,seq1,seq1_copies,seq1_mods,seq2_name,seq2_type,seq2,seq2_copies,seq2_mods,seq3_name,seq3_type,seq3,seq3_copies,seq3_mods,pocket_binder,pocket_contacts,covalent_bonds",
        "Complex One (test),A,protein,MKTAYIAKQRQISFVK,2,SEP:3;TPO:5,protA,protein,GSDKIWHL,1,,lig1,ligand,ATP,1,,lig1,A:4;protA:2,A:4:SG:protA:2:CA",
        "SimpleSmilesAndNa,P1,protein,ACDEFGHIKLMNPQRSTVWY,1,,eth,ligand,CCO,1,,sod,ion,NA,1,,,,",
        "NucleicTest,D1,dna,ACGTACGT,1,5CM:2,R1,rna,ACGUAU,1,PSU:3,,,,,,,,",
        "InvalidRow,Bad,protein,MKT123INVALID,1,,,,,,,,,,,,,,",
    ])
    csv_path = tmp_path / "batch.csv"
    csv_path.write_text(csv_text, encoding="utf-8")

    proc = UnifiedCSVProcessor(EMBEDDED_REFERENCE_CSV)
    valid, invalid = proc.parse_csv(str(csv_path))
    assert len(valid) == 3
    assert len(invalid) == 1
    assert invalid[0]["name"] == "InvalidRow"

    c1, c2, _ = valid
    assert c1["chain_map"] == {"A": "A", "B": "A", "C": "protA", "D": "lig1"}
    assert c1["pocket"] == {"binder": "D", "contacts": [("A", 4), ("C", 2)]}
    assert c1["covalent_bonds"][0]["chain1"] == "A"
    assert c1["covalent_bonds"][0]["chain2"] == "C"

    b_yaml = to_boltz2_yaml(c1, single_sequence=True, predict_affinity=True)
    assert b_yaml["sequences"][0]["protein"]["msa"] == "empty"
    assert b_yaml["sequences"][0]["protein"]["modifications"] == [
        {"position": 3, "ccd": "SEP"},
        {"position": 5, "ccd": "TPO"},
    ]
    assert b_yaml["sequences"][2]["ligand"] == {"id": "D", "ccd": "ATP"}
    assert b_yaml["properties"] == [{"affinity": {"binder": "D"}}]

    p_json = to_protenix_json_entry(c1)
    assert p_json["covalent_bonds"] == [
        {
            "entity1": 1, "copy1": 1, "position1": 4, "atom1": "SG",
            "entity2": 2, "copy2": 1, "position2": 2, "atom2": "CA",
        }
    ]
    p_json2 = to_protenix_json_entry(c2)
    assert p_json2["sequences"][1]["ligand"]["ligand"] == "CCO"
    assert p_json2["sequences"][2]["ligand"]["ligand"] == "CCD_NA"

    of3_q = to_openfold3_query(c1)
    assert of3_q["chains"][0]["non_canonical_residues"] == {"3": "SEP", "5": "TPO"}
    assert of3_q["chains"][2]["ccd_codes"] == ["ATP"]

    if_json = to_intellifold_af3_json(c1, model_seeds=[42, 43])
    assert if_json["dialect"] == "alphafold3"
    assert if_json["version"] == 2
    assert if_json["bondedAtomPairs"] == [[["A", 4, "SG"], ["C", 2, "CA"]]]

    fasta, warns = to_chai1_fasta(c2)
    assert not warns
    assert ">ligand|name=B\nCCO\n" in fasta
    assert ">ligand|name=C\n[Na+]\n" in fasta

    ef_spec = to_esmfold2_spec(c1)
    assert ef_spec["sequences"][2]["ccd"] == ["ATP"]
    assert ef_spec["pocket"]["binder"] == "D"


def test_msa_manifest_per_chain_depth_cap_and_zip_cache(tmp_path: Path) -> None:
    _MSA_INDEX_CACHE.clear()
    raw_a3m = ">query\nACDE\x00\n>hit1 OX=9606\nACdDE\n>bad_ragged\nAC\n>hit2 OX=3702\nAC-E\n"
    clean = sanitize_a3m_text(raw_a3m)
    assert "\x00" not in clean
    assert "bad_ragged" not in clean
    capped = truncate_a3m_text(clean, 2)
    assert capped.count(">") == 2

    # Exact origin/master msa_manifest.json schema
    msa_dir = tmp_path / "MSA_Results"
    (msa_dir / "individual").mkdir(parents=True)
    seq1 = "MKTAYIAK"
    seq2 = "GSDKIWHL"
    sha1 = sequence_sha256(seq1)
    sha2 = sequence_sha256(seq2)
    ind_file = msa_dir / "individual" / "protA.a3m"
    aa_pool = "ACDEFGHIKLMNPQRSTVWY"
    homologs = "".join(f">h{i} OX={i}\n{aa_pool[i % 20]}{aa_pool[(i // 20) % 20]}TAYIAK\n" for i in range(60))
    ind_file.write_text(f">query\n{seq1}\n" + homologs, encoding="utf-8")
    msa_manifest = {
        sha1: {
            "filename": "protA.a3m",
            "computed_date": "2026-07-26",
            "seq_len": len(seq1),
            "n_homologs": 60,
            "names": ["protA"],
            "database": "env",
            "server": "https://api.colabfold.com",
        }
    }
    (msa_dir / "msa_manifest.json").write_text(json.dumps(msa_manifest), encoding="utf-8")

    # Partial complex: chain 1 resolves by hash even under a different name; chain 2 missing -> still uses library
    mixed_job = {
        "name": "RenamedComplex",
        "tokens": 16,
        "entities": [
            {"type": "protein", "user_name": "renamed_chain_1", "seq_sha256": sha1, "sequence": seq1},
            {"type": "protein", "user_name": "missing_chain_2", "seq_sha256": sha2, "sequence": seq2},
        ],
    }
    msa_map, stats = find_precomputed_msas_for_job(mixed_job, str(msa_dir))
    assert stats["use_library"] is True
    assert stats["matched"] == 1
    assert stats["total"] == 2
    assert msa_map[sha1]["source"] == "hash"
    assert msa_map[sha1]["unpaired"] == str(ind_file)

    pf = preflight_msa_summary([mixed_job], str(msa_dir))
    assert pf["partial_reuse"] == 1

    # Depth-aware sorting: short chain with deep MSA outranks longer shallow chain
    deep_short = {"name": "deep", "tokens": 150, "entities": [{"type": "protein", "user_name": "x", "seq_sha256": sha1, "sequence": seq1}]}
    shallow_long = {"name": "shallow", "tokens": 160, "entities": [{"type": "protein", "user_name": "y", "seq_sha256": sha2, "sequence": seq2}]}
    ordered = sort_jobs_depth_aware([shallow_long, deep_short], str(msa_dir))
    assert ordered[0]["name"] == "deep"

    # Boltz CSV conversion
    out_csv = tmp_path / "out.csv"
    convert_a3m_to_boltz_csv(str(ind_file), str(out_csv), depth_cap=10)
    csv_lines = out_csv.read_text(encoding="utf-8").splitlines()
    assert csv_lines[0] == "key,sequence"
    assert len(csv_lines) == 11  # header + 10 rows

    # resolve_msa_root handles explicit .zip without .zip.zip bug
    zpath = tmp_path / "my_msas.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("MSA_Results/msa_manifest.json", json.dumps(msa_manifest))
    resolved = resolve_msa_root(str(zpath), extract_dir=str(tmp_path / "extracted"))
    assert os.path.isdir(resolved)

    # Zipped compile cache round-trip
    src_cache = tmp_path / "local_xla"
    src_cache.mkdir()
    (src_cache / "entry.bin").write_bytes(b"compiled_kernel")
    drive_zip = str(tmp_path / "drive_cache" / "xla.zip")
    assert save_zipped_cache(str(src_cache), drive_zip, max_gb=2.0)
    dst_cache = tmp_path / "restored_xla"
    assert restore_zipped_cache(drive_zip, str(dst_cache))
    assert (dst_cache / "entry.bin").read_bytes() == b"compiled_kernel"


def test_autopurge_complexes_only_and_scheduler(tmp_path: Path) -> None:
    # High-PAE complex gets coordinates purged while keeping JSON; monomer is NEVER purged
    cdir = tmp_path / "complex_job"
    cdir.mkdir()
    cif = cdir / "model.cif"
    cif.write_text("data_test\n", encoding="utf-8")
    conf = cdir / "full_data.json"
    conf.write_text(json.dumps({
        "token_chain_ids": ["A", "A", "B", "B"],
        "token_pair_pae": [
            [0.5, 0.8, 12.0, 14.0],
            [0.8, 0.5, 11.0, 13.0],
            [12.0, 11.0, 0.5, 0.7],
            [14.0, 13.0, 0.7, 0.5],
        ],
    }), encoding="utf-8")

    # Monomer flag False -> never purged
    assert maybe_autopurge_complex(str(cdir), is_complex=False, enabled=True, pae_threshold=2.0) is False
    assert cif.exists()
    # Complex + enabled -> purged, JSON preserved
    assert maybe_autopurge_complex(str(cdir), is_complex=True, enabled=True, pae_threshold=2.0) is True
    assert not cif.exists()
    assert conf.exists()

    assert estimate_vram_gib(1000) > estimate_vram_gib(500)
    small_jobs = [{"tokens": 300}, {"tokens": 350}, {"tokens": 400}]
    large_jobs = [{"tokens": 1200}, {"tokens": 300}]
    assert plan_worker_count(small_jobs, total_vram_gib=15.0) == 1
    assert plan_worker_count(small_jobs, total_vram_gib=96.0) == 2
    assert plan_worker_count(large_jobs, total_vram_gib=96.0) == 1

    rc, tail = run_process_with_timeout([sys.executable, "-c", "import time; time.sleep(30)"], timeout_sec=1)
    assert rc == -1
    assert any("TIMEOUT" in line for line in tail)
