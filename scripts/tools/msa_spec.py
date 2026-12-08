"""Cell specifications for Colab_MSA/MSA.ipynb (6 cells, CPU-only, msa_manifest.json compatible)."""

from __future__ import annotations

REPO_RAW_BASE = "https://colab.research.google.com/github/JKourelis/Colab-AllAtom-ProteinFolding/blob/master"


def build_msa_cells(ref_code: str, csv_code: str, runtime_code: str) -> list[tuple[str, str]]:
    """Return list of (cell_type, source) tuples for Colab_MSA/MSA.ipynb."""
    badge = (
        f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
        f"({REPO_RAW_BASE}/Colab_MSA/MSA.ipynb)"
    )

    cell0 = f"""# MSA Pre-computation Notebook (CPU-Only)

{badge}

Build and maintain a reusable Google Drive MSA library for every unique protein sequence in your batch CSV. **No GPU is required.**

## Why pre-compute MSAs?
- **Accumulating library (`msa_manifest.json`)**: sequences are indexed by SHA-256 so existing MSAs are reused across new CSVs, job renames, and all eight folding notebooks.
- **Resilient ColabFold fetching**: extracts and merges all `.a3m` files (`uniref` and environmental hits), strips NUL bytes, and retries dropped fetches with exponential backoff.
- **Optional AFDB/PDB templates**: downloads candidate template mmCIFs concurrently (~2–5 s per chain on average, cached on re-runs).

## Output structure
```
MSA_Results/
├── msa_manifest.json      # Sequence SHA-256 index read by all folding notebooks
├── individual/            # One sanitized .a3m per unique protein sequence
├── paired/                # Per-job paired (or query-only) .a3m files
└── templates/             # Optional AFDB and PDB structures
```

## Citation
- Kourelis, J., Bentham, A., & Bozkurt, T. (2026). Computational biology for plant immunity: from structure prediction and protein–protein interactions to bioengineered disease resistance. *New Phytologist*. https://doi.org/10.1111/nph.71772
- Mirdita, M., *et al.* (2022). ColabFold: making protein folding accessible to all. *Nature Methods*, 19(6), 679–682.
"""

    cell1 = """#@title Cell 1: Upload CSV and Mount Google Drive
#@markdown Upload your unified CSV file and mount Google Drive to grow your reusable `MSA_Results` library.
import os

use_gdrive = True  #@param {type:"boolean"}
gdrive_folder = "MSA_Results"  #@param {type:"string"}
skip_invalid_rows = True  #@param {type:"boolean"}
csv_path_override = ""  #@param {type:"string"}
#@markdown > Leave `csv_path_override` empty to upload via browser.

global_settings = globals().get("global_settings", {})

drive_output_dir = ""
if use_gdrive:
    try:
        from google.colab import drive
        if not os.path.ismount("/content/drive"):
            drive.mount("/content/drive", force_remount=False)
        drive_output_dir = os.path.join("/content/drive/MyDrive", gdrive_folder.strip() or "MSA_Results")
        os.makedirs(drive_output_dir, exist_ok=True)
        print(f"Google Drive MSA library folder: {drive_output_dir}")
    except Exception as exc:
        print(f"[Drive warning] Could not mount Google Drive ({exc}); saving locally only.")

csv_path = csv_path_override.strip()
if not csv_path:
    from google.colab import files
    uploaded = files.upload()
    if not uploaded:
        raise RuntimeError("No CSV file uploaded.")
    csv_path = os.path.abspath(next(iter(uploaded.keys())))

if not os.path.isfile(csv_path):
    raise FileNotFoundError(f"CSV file not found: {csv_path}")

global_settings.update({
    "csv_path": csv_path,
    "use_gdrive": use_gdrive,
    "gdrive_folder": gdrive_folder.strip() or "MSA_Results",
    "drive_output_dir": drive_output_dir,
    "skip_invalid_rows": skip_invalid_rows,
})
print(f"Loaded CSV: {csv_path}")
"""

    cell2 = """#@title Cell 2: Install Dependencies (CPU-Only, Zero Restart)
import subprocess
import sys

missing = []
for mod, pkg in [("requests", "requests"), ("pandas", "pandas"), ("yaml", "pyyaml")]:
    try:
        __import__(mod)
    except ImportError:
        missing.append(pkg)
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
    print(f"Installed: {', '.join(missing)}")
else:
    print("All required dependencies are already present.")
"""

    cell3 = (
        "#@title Cell 3: Load CSV Processor, ColabFold MSA Client & Pairing Engine\n"
        + ref_code
        + "\n\n"
        + csv_code
        + "\n\n"
        + runtime_code
        + """

import concurrent.futures
import requests


def extract_taxid(header: str) -> str:
    for pat in (r"\\bOX=(\\d+)", r"\\bTaxID=(\\d+)", r"\\btaxid[=:](\\d+)"):
        m = re.search(pat, header, flags=re.IGNORECASE)
        if m:
            return m.group(1)
    return ""


def parse_a3m_records(a3m_text: str) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    cur_h = None
    cur_s: list[str] = []
    for line in sanitize_a3m_text(a3m_text).splitlines():
        if line.startswith(">"):
            if cur_h is not None and cur_s:
                records.append((cur_h, "".join(cur_s)))
            cur_h = line
            cur_s = []
        else:
            cur_s.append(line.strip())
    if cur_h is not None and cur_s:
        records.append((cur_h, "".join(cur_s)))
    return records


def pair_job_msas(
    protein_entities: list[dict[str, Any]],
    a3m_by_sha: dict[str, str],
    pairing_mode: str = "none",
) -> dict[str, str]:
    unique_ents: list[dict[str, Any]] = []
    seen: set[str] = set()
    for ent in protein_entities:
        if ent["seq_sha256"] not in seen:
            seen.add(ent["seq_sha256"])
            unique_ents.append(ent)

    if pairing_mode == "none" or len(unique_ents) < 2:
        return {
            ent["seq_sha256"]: f">{ent['user_name']}\\n{ent['sequence']}\\n"
            for ent in unique_ents
        }

    per_chain_tax: list[dict[str, tuple[str, str]]] = []
    for ent in unique_ents:
        recs = parse_a3m_records(a3m_by_sha.get(ent["seq_sha256"], ""))
        tax_map: dict[str, tuple[str, str]] = {}
        for h, s in recs[1:]:
            tid = extract_taxid(h)
            if tid and tid not in tax_map:
                tax_map[tid] = (h, s)
        per_chain_tax.append(tax_map)

    all_tids: dict[str, int] = {}
    for tm in per_chain_tax:
        for tid in tm:
            all_tids[tid] = all_tids.get(tid, 0) + 1

    min_chains = len(unique_ents) if pairing_mode == "complete" else 2
    shared_tids = sorted(
        [tid for tid, cnt in all_tids.items() if cnt >= min_chains],
        key=lambda tid: (-all_tids[tid], tid),
    )

    paired_out: dict[str, str] = {}
    for ent, tm in zip(unique_ents, per_chain_tax):
        lines = [f">{ent['user_name']}", ent["sequence"]]
        gap_seq = "-" * len(ent["sequence"])
        for tid in shared_tids:
            if tid in tm:
                h, s = tm[tid]
                lines.append(h)
                lines.append(s)
            else:
                lines.append(f">gap_OX={tid}")
                lines.append(gap_seq)
        paired_out[ent["seq_sha256"]] = "\\n".join(lines) + "\\n"
    return paired_out


def fetch_afdb_cif(uniprot_id: str, out_dir: str, timeout: int = 30) -> str:
    uid = uniprot_id.strip().upper()
    out_path = os.path.join(out_dir, f"{uid}.cif")
    if os.path.isfile(out_path) and os.path.getsize(out_path) > 100:
        return out_path
    os.makedirs(out_dir, exist_ok=True)
    for ver in ("v6", "v4"):
        url = f"https://alphafold.ebi.ac.uk/files/AF-{uid}-F1-model_{ver}.cif"
        try:
            r = requests.get(url, timeout=timeout)
            if r.status_code == 200 and len(r.content) > 100:
                with open(out_path, "wb") as f:
                    f.write(r.content)
                return out_path
        except Exception:
            continue
    return ""


def fetch_pdb_cif(pdb_id: str, out_dir: str, timeout: int = 30) -> str:
    pid = pdb_id.strip().lower()[:4]
    out_path = os.path.join(out_dir, f"{pid}.cif")
    if os.path.isfile(out_path) and os.path.getsize(out_path) > 100:
        return out_path
    os.makedirs(out_dir, exist_ok=True)
    url = f"https://files.rcsb.org/download/{pid.upper()}.cif.gz"
    try:
        r = requests.get(url, timeout=timeout)
        if r.status_code == 200 and len(r.content) > 100:
            data = gzip.decompress(r.content)
            with open(out_path, "wb") as f:
                f.write(data)
            return out_path
    except Exception:
        pass
    return ""


processor = UnifiedCSVProcessor(EMBEDDED_REFERENCE_CSV)
valid_jobs, invalid_jobs = processor.parse_csv(global_settings["csv_path"])
print(f"Parsed {len(valid_jobs)} valid job(s), {len(invalid_jobs)} invalid job(s).")
for bad in invalid_jobs:
    print(f"  [INVALID] Row {bad['row_index']} ({bad['name']}): {'; '.join(bad['errors'])}")
if invalid_jobs and not global_settings.get("skip_invalid_rows", True):
    raise ValueError("Invalid CSV rows detected and skip_invalid_rows is False.")
if not valid_jobs:
    raise ValueError("No valid jobs found in CSV.")
global_settings["jobs"] = valid_jobs
"""
    )

    cell4 = """#@title Cell 4: Configure MSA Search, Retries & Optional Templates
msa_mode = "env"  #@param ["env", "all"]
#@markdown > `env`: UniRef30 + ColabFoldDB (recommended). `all`: UniRef30 + EnvDB.
pairing_mode = "none"  #@param ["none", "greedy", "complete"]
#@markdown > `none`: query-only paired stubs (matches standard per-chain library reuse). `greedy` / `complete`: NCBI TaxID pairing across chains.
max_msa_seqs = 0  #@param {type:"integer"}
#@markdown > Optional cap on sequences saved per individual MSA (`0` = keep all).
msa_retry_rounds = 3  #@param {type:"integer"}
#@markdown > Exponential-backoff retry rounds (10 s / 20 s / 40 s) for failed ColabFold API fetches (`0` disables retries).
refresh_existing = False  #@param {type:"boolean"}
#@markdown > When `False`, reuses sequences already in `msa_manifest.json` and preserves their original date.
colabfold_host = "https://api.colabfold.com"  #@param {type:"string"}
fetch_afdb_templates = False  #@param {type:"boolean"}
fetch_pdb_templates = False  #@param {type:"boolean"}
#@markdown > Measured cost for template downloads: ~2–5 s per shallow chain, up to ~20–30 s for large PDB-rich proteins (cached on re-runs).
max_templates_per_protein = 3  #@param {type:"integer"}

global_settings["msa_config"] = {
    "msa_mode": msa_mode,
    "pairing_mode": pairing_mode,
    "max_msa_seqs": int(max_msa_seqs),
    "msa_retry_rounds": int(msa_retry_rounds),
    "refresh_existing": bool(refresh_existing),
    "colabfold_host": colabfold_host.strip(),
    "fetch_afdb_templates": bool(fetch_afdb_templates),
    "fetch_pdb_templates": bool(fetch_pdb_templates),
    "max_templates_per_protein": int(max_templates_per_protein),
}
print("MSA settings:", json.dumps(global_settings["msa_config"], indent=2))
"""

    cell5 = """#@title Cell 5: Run Accumulating MSA Library Search & Export `msa_manifest.json`
import json
import os
import re
import time
import zipfile

cfg = global_settings["msa_config"]
jobs = global_settings["jobs"]
output_base = global_settings.get("drive_output_dir") or "/content/MSA_Results"
ind_dir = os.path.join(output_base, "individual")
paired_dir = os.path.join(output_base, "paired")
tpl_dir = os.path.join(output_base, "templates")
os.makedirs(ind_dir, exist_ok=True)
os.makedirs(paired_dir, exist_ok=True)
if cfg["fetch_afdb_templates"] or cfg["fetch_pdb_templates"]:
    os.makedirs(tpl_dir, exist_ok=True)

today = time.strftime("%Y-%m-%d", time.gmtime())
manifest_path = os.path.join(output_base, "msa_manifest.json")
msa_manifest: dict[str, Any] = {}
if os.path.isfile(manifest_path):
    try:
        msa_manifest = json.load(open(manifest_path, encoding="utf-8"))
        print(f"Loaded existing msa_manifest.json ({len(msa_manifest)} sequence(s) in library).")
    except Exception:
        msa_manifest = {}

# 1. Deduplicate unique protein sequences by SHA-256
unique_proteins: dict[str, dict[str, Any]] = {}
name_counts: dict[str, int] = {}
for job in jobs:
    for ent in job["entities"]:
        if ent["type"] != "protein":
            continue
        sha = ent["seq_sha256"]
        if sha not in unique_proteins:
            uname = sanitize_jobname(ent["user_name"])
            name_counts[uname] = name_counts.get(uname, 0) + 1
            unique_proteins[sha] = {
                "sha256": sha,
                "user_name": uname,
                "sequence": ent["sequence"],
                "length": len(ent["sequence"]),
            }

for sha, rec in unique_proteins.items():
    existing = msa_manifest.get(sha, {})
    if existing.get("filename") and os.path.isfile(os.path.join(ind_dir, existing["filename"])):
        rec["filename"] = existing["filename"]
    else:
        base = rec["user_name"]
        rec["filename"] = f"{base}_{sha[:8]}.a3m" if name_counts.get(base, 0) > 1 else f"{base}.a3m"

print(f"Unique protein sequences across {len(jobs)} job(s): {len(unique_proteins)}")
client = ColabFoldMSAClient(host_url=cfg["colabfold_host"])
a3m_by_sha: dict[str, str] = {}
to_fetch: list[dict[str, Any]] = []

t0 = time.time()
for rec in unique_proteins.values():
    sha = rec["sha256"]
    out_a3m = os.path.join(ind_dir, rec["filename"])
    if (not cfg["refresh_existing"]) and os.path.isfile(out_a3m) and os.path.getsize(out_a3m) > 0:
        with open(out_a3m, "r", encoding="utf-8", errors="replace") as f:
            txt = sanitize_a3m_text(f.read())
        a3m_by_sha[sha] = txt
        entry = msa_manifest.get(sha, {})
        names = sorted(set(entry.get("names", [])) | {rec["user_name"]})
        if not entry:
            entry = {
                "filename": rec["filename"],
                "computed_date": today,
                "seq_len": rec["length"],
                "n_homologs": max(0, sum(1 for l in txt.splitlines() if l.startswith(">")) - 1),
                "database": cfg["msa_mode"],
                "server": cfg["colabfold_host"],
            }
        entry["names"] = names
        msa_manifest[sha] = entry
    else:
        to_fetch.append(rec)

print(f"Cache hits: {len(a3m_by_sha)} | To fetch from ColabFold API: {len(to_fetch)}")


def _fetch_one(rec: dict[str, Any]) -> bool:
    sha = rec["sha256"]
    out_a3m = os.path.join(ind_dir, rec["filename"])
    t_s = time.time()
    try:
        merged_a3m, _ = client.search(rec["sequence"], mode=cfg["msa_mode"])
        if cfg["max_msa_seqs"] > 0:
            merged_a3m = truncate_a3m_text(merged_a3m, cfg["max_msa_seqs"])
        with open(out_a3m, "w", encoding="utf-8") as f:
            f.write(merged_a3m)
        a3m_by_sha[sha] = merged_a3m
        n_homologs = max(0, sum(1 for l in merged_a3m.splitlines() if l.startswith(">")) - 1)
        prev_names = set(msa_manifest.get(sha, {}).get("names", []))
        msa_manifest[sha] = {
            "filename": rec["filename"],
            "computed_date": today,
            "seq_len": rec["length"],
            "n_homologs": n_homologs,
            "names": sorted(prev_names | {rec["user_name"]}),
            "database": cfg["msa_mode"],
            "server": cfg["colabfold_host"],
        }
        print(f"  [OK] {rec['user_name']} ({n_homologs} homologs, {time.time() - t_s:.1f}s)")
        return True
    except Exception as exc:
        print(f"  [FAILED] {rec['user_name']}: {exc}")
        return False


failed: list[dict[str, Any]] = []
for idx, rec in enumerate(to_fetch, start=1):
    print(f"[{idx}/{len(to_fetch)}] Searching {rec['user_name']} ({rec['length']} aa)...")
    if not _fetch_one(rec):
        failed.append(rec)

# Exponential-backoff retry rounds (10 s, 20 s, 40 s)
for rnd in range(1, cfg["msa_retry_rounds"] + 1):
    if not failed:
        break
    wait_s = 5 * (2 ** rnd)
    print(f"\\nRetry round {rnd}/{cfg['msa_retry_rounds']} for {len(failed)} failed sequence(s); waiting {wait_s}s...")
    time.sleep(wait_s)
    still_failed = []
    for rec in failed:
        if not _fetch_one(rec):
            still_failed.append(rec)
    failed = still_failed

if failed:
    print(f"\\n[WARN] Permanently failed after retries ({len(failed)}): {[r['user_name'] for r in failed]}")
    print("  Folding notebooks will use query-only stubs for missing chains in mixed complexes, or search online if no chain resolves.")

# 2. Optional concurrent AFDB / PDB templates
if cfg["fetch_afdb_templates"] or cfg["fetch_pdb_templates"]:
    tasks = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for sha, rec in unique_proteins.items():
            if sha not in a3m_by_sha:
                continue
            headers = [l for l in a3m_by_sha[sha].splitlines() if l.startswith(">")][1:]
            if cfg["fetch_afdb_templates"]:
                uids = []
                for h in headers:
                    m = re.search(r"UniRef100_([A-Z0-9]{6,10})", h)
                    if m and m.group(1) not in uids:
                        uids.append(m.group(1))
                    if len(uids) >= cfg["max_templates_per_protein"]:
                        break
                for uid in uids:
                    tasks.append(pool.submit(fetch_afdb_cif, uid, os.path.join(tpl_dir, rec["user_name"], "AFDB")))
            if cfg["fetch_pdb_templates"]:
                pids = []
                for h in headers:
                    m = re.search(r"\\b([0-9][A-Za-z0-9]{3})_[A-Za-z0-9]+", h)
                    if m and m.group(1).lower() not in pids:
                        pids.append(m.group(1).lower())
                    if len(pids) >= cfg["max_templates_per_protein"]:
                        break
                for pid in pids:
                    tasks.append(pool.submit(fetch_pdb_cif, pid, os.path.join(tpl_dir, rec["user_name"], "PDB")))
        fetched = sum(1 for f in concurrent.futures.as_completed(tasks) if f.result())
    print(f"Downloaded {fetched} template mmCIF file(s).")

# 3. Write per-job paired (or query-only) files
for job in jobs:
    prot_ents = [e for e in job["entities"] if e["type"] == "protein"]
    if not prot_ents:
        continue
    paired_map = pair_job_msas(prot_ents, a3m_by_sha, pairing_mode=cfg["pairing_mode"])
    written: set[str] = set()
    for ent in prot_ents:
        sha = ent["seq_sha256"]
        if sha in written:
            continue
        written.add(sha)
        uname = sanitize_jobname(ent["user_name"])
        p_path = os.path.join(paired_dir, f"{job['name']}_{uname}_paired.a3m")
        with open(p_path, "w", encoding="utf-8") as f:
            f.write(paired_map[sha])

# 4. Persist msa_manifest.json (byte-compatible with all 8 folding notebooks)
with open(manifest_path, "w", encoding="utf-8") as f:
    json.dump(msa_manifest, f, indent=2)

print(f"\\nMSA library update complete in {time.time() - t0:.1f}s ({len(msa_manifest)} sequence(s) indexed).")
print(f"Manifest saved: {manifest_path}")
print(f"Set msa_folder = '{output_base}' in Cell 1 of any folding notebook.")

if not global_settings.get("drive_output_dir"):
    zip_path = "/content/MSA_Results.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(output_base):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for fn in sorted(files):
                if fn.endswith(".zip"):
                    continue
                fp = os.path.join(root, fn)
                zf.write(fp, os.path.relpath(fp, output_base))
    try:
        from google.colab import files
        files.download(zip_path)
    except Exception:
        print(f"Archive ready at: {zip_path}")
"""

    return [
        ("markdown", cell0),
        ("code", cell1),
        ("code", cell2),
        ("code", cell3),
        ("code", cell4),
        ("code", cell5),
    ]
