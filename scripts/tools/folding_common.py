"""Common cell builders shared by all six folding Colab notebooks."""

from __future__ import annotations

REPO_COLAB_BASE = "https://colab.research.google.com/github/JKourelis/Colab-AllAtom-ProteinFolding/blob/master"

CSV_FORMAT_MD = """## Unified CSV Format
All notebooks accept the same CSV (`csv_template.csv`):
- **Required**: `jobname`, `seq1_name`, `seq1_type` (`protein`, `dna`, `rna`, `ligand`, `ccd`, `smiles`), `seq1`
- **Optional**: `seq1_copies` (default `1`), `seq1_mods` (for example `SEP:8;TPO:12`), additional `seq2..seq10`, `pocket_binder`, `pocket_contacts` (`A:10;A:15`), `covalent_bonds` (`A:10:SG:B:1:C1`)"""


def make_header_cell(
    title: str,
    notebook_relpath: str,
    description: str,
    gpu_note: str,
    citation_block: str,
    extra_notes: str = "",
) -> str:
    badge = (
        f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
        f"({REPO_COLAB_BASE}/{notebook_relpath})"
    )
    parts = [
        f"# {title}",
        "",
        badge,
        "",
        description,
        "",
        f"**GPU Requirements:** {gpu_note}",
        "",
        "## Quick Start (Zero Kernel Restart)",
        "1. **Cell 1**: Upload your CSV, mount Google Drive (optional), and point to pre-computed MSAs if available.",
        "2. **Cell 2**: Install the engine into an isolated `uv` virtual environment and verify GPU kernels (no Colab kernel restart required).",
        "3. **Cell 3**: Parse and validate all jobs from the CSV.",
        "4. **Cell 4**: Configure prediction and acceleration parameters.",
        "5. **Cell 5**: Run persistent batch folding, background Drive export, and single-pass `ipSAE_batch` analysis.",
        "",
        CSV_FORMAT_MD,
    ]
    if extra_notes:
        parts.extend(["", extra_notes])
    parts.extend([
        "",
        "## Citation",
        "",
        "If you use this notebook, cite both the Colab suite paper and the structure-prediction tool:",
        "",
        "- Kourelis, J., Bentham, A., & Bozkurt, T. (2026). Computational biology for plant immunity: from structure prediction and protein–protein interactions to bioengineered disease resistance. *New Phytologist*. https://doi.org/10.1111/nph.71772",
        "",
        citation_block,
    ])
    return "\n".join(parts) + "\n"


def make_upload_cell(default_gdrive_folder: str) -> str:
    return f"""#@title Cell 1: Upload CSV and Mount Google Drive
#@markdown Upload your unified CSV file and optionally mount Google Drive for automatic output export and cache persistence.
import os

use_gdrive = True  #@param {{type:"boolean"}}
gdrive_folder = "{default_gdrive_folder}"  #@param {{type:"string"}}
msa_folder = ""  #@param {{type:"string"}}
#@markdown > Optional path (local or inside Drive) to your `MSA_Results` folder or `.zip` from the MSA notebook. Leave empty for online/single-sequence mode.
reuse_compile_cache = True  #@param {{type:"boolean"}}
#@markdown > Persist zipped JAX/Triton compile caches (<= 2 GB) on Drive across sessions. Model weights always download directly from upstream (faster than Drive FUSE).
skip_invalid_rows = True  #@param {{type:"boolean"}}
csv_path_override = ""  #@param {{type:"string"}}
#@markdown > Leave `csv_path_override` empty to upload via browser.

global_settings = globals().get("global_settings", {{}})

drive_output_dir = ""
drive_cache_dir = ""
if use_gdrive:
    try:
        from google.colab import drive
        if not os.path.ismount("/content/drive"):
            drive.mount("/content/drive", force_remount=False)
        drive_output_dir = os.path.join("/content/drive/MyDrive", gdrive_folder.strip() or "{default_gdrive_folder}")
        os.makedirs(drive_output_dir, exist_ok=True)
        print(f"Google Drive output folder: {{drive_output_dir}}")
        if reuse_compile_cache:
            drive_cache_dir = os.path.join(drive_output_dir, "compile_cache")
            os.makedirs(drive_cache_dir, exist_ok=True)
    except Exception as exc:
        print(f"[Drive warning] Could not mount Google Drive ({{exc}}); saving locally only.")

csv_path = csv_path_override.strip()
if not csv_path:
    from google.colab import files
    uploaded = files.upload()
    if not uploaded:
        raise RuntimeError("No CSV file uploaded.")
    csv_path = os.path.abspath(next(iter(uploaded.keys())))

if not os.path.isfile(csv_path):
    raise FileNotFoundError(f"CSV file not found: {{csv_path}}")

global_settings.update({{
    "csv_path": csv_path,
    "use_gdrive": use_gdrive,
    "gdrive_folder": gdrive_folder.strip() or "{default_gdrive_folder}",
    "drive_output_dir": drive_output_dir,
    "drive_cache_dir": drive_cache_dir,
    "reuse_compile_cache": reuse_compile_cache,
    "msa_folder": msa_folder.strip(),
    "skip_invalid_rows": skip_invalid_rows,
}})
print(f"Loaded CSV: {{csv_path}}")
"""


def make_processor_cell(tool_label: str, ref_code: str, csv_code: str, runtime_code: str) -> str:
    return (
        f"#@title Cell 3: {tool_label} CSV Processor & Runtime Utilities\n"
        + ref_code
        + "\n\n"
        + csv_code
        + "\n\n"
        + runtime_code
        + """

processor = UnifiedCSVProcessor(EMBEDDED_REFERENCE_CSV)
valid_jobs, invalid_jobs = processor.parse_csv(global_settings["csv_path"])

print(f"Embedded chemical reference loaded: {len(processor.all_ccd_codes)} entries (Sodium 'NA' present: {'NA' in processor.ion_lookup})")
print(f"Parsed {len(valid_jobs)} valid job(s), {len(invalid_jobs)} invalid job(s).")

for job in valid_jobs:
    ent_desc = ", ".join(f"{e['user_name']}({e['type']}x{e['copies']})" for e in job["entities"])
    print(f"  [OK] {job['name']} (~{job['tokens']} tokens): {ent_desc}")
    for w in job.get("warnings", []):
        print(f"       [WARN] {w}")

for bad in invalid_jobs:
    print(f"  [INVALID] Row {bad['row_index']} ({bad['name']}): {'; '.join(bad['errors'])}")

if invalid_jobs and not global_settings.get("skip_invalid_rows", True):
    raise ValueError("Invalid CSV rows found and skip_invalid_rows is False.")
if not valid_jobs:
    raise ValueError("No valid jobs remain after CSV validation.")

global_settings["jobs"] = valid_jobs
global_settings["invalid_jobs"] = invalid_jobs
"""
    )


UV_BOOTSTRAP_SNIPPET = """
import json
import os
import shutil
import subprocess
import sys

def ensure_uv() -> str:
    uv_bin = shutil.which("uv")
    if uv_bin:
        return uv_bin
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    uv_bin = shutil.which("uv")
    if not uv_bin:
        candidate = os.path.expanduser("~/.local/bin/uv")
        if os.path.isfile(candidate):
            uv_bin = candidate
    if not uv_bin:
        raise RuntimeError("Failed to install uv.")
    return uv_bin

def ensure_pynvml() -> None:
    try:
        import pynvml  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nvidia-ml-py"], check=False)

def get_quick_gpu_info() -> dict:
    ensure_pynvml()
    info = {"available": False, "name": "CPU", "vram_gib": 0.0, "compute_cap": 0.0, "sm": "none", "driver": "unknown"}
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(h)
        if isinstance(name, bytes):
            name = name.decode("utf-8", errors="replace")
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        maj, min_ = pynvml.nvmlDeviceGetCudaComputeCapability(h)
        drv = pynvml.nvmlSystemGetDriverVersion()
        if isinstance(drv, bytes):
            drv = drv.decode("utf-8", errors="replace")
        info.update({
            "available": True,
            "name": name,
            "vram_gib": round(mem.total / (1024 ** 3), 2),
            "compute_cap": float(f"{maj}.{min_}"),
            "sm": f"sm_{maj}{min_}",
            "driver": drv,
        })
        pynvml.nvmlShutdown()
        return info
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version", "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 4:
                maj, min_ = parts[2].split(".")
                info.update({
                    "available": True,
                    "name": parts[0],
                    "vram_gib": round(float(parts[1]) / 1024.0, 2),
                    "compute_cap": float(parts[2]),
                    "sm": f"sm_{maj}{min_}",
                    "driver": parts[3],
                })
    except Exception:
        pass
    return info

def discover_nvidia_ld_path(venv_py: str) -> str:
    cmd = (
        "import glob, os, sysconfig; "
        "sp = sysconfig.get_paths().get('purelib', ''); "
        "dirs = sorted(glob.glob(os.path.join(sp, 'nvidia', '*', 'lib'))); "
        "print(':'.join(d for d in dirs if os.path.isdir(d)))"
    )
    res = subprocess.run([venv_py, "-c", cmd], capture_output=True, text=True)
    return res.stdout.strip() if res.returncode == 0 else ""

def run_checked(cmd: list[str], env: dict | None = None, cwd: str | None = None) -> None:
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env, cwd=cwd)
"""
