"""Shared Google Colab runtime, GPU probing, msa_manifest.json resolution, export, and ipSAE helpers.

Written as self-contained Python (stdlib + requests/pynvml) so it embeds
directly into standalone Colab notebooks without external repository imports.
"""

from __future__ import annotations

import concurrent.futures
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from collections import deque
from pathlib import Path
from typing import Any


# =====================================================================
# GPU & cuEquivariance Probing (pynvml, binary GiB, zero parent CUDA ctx)
# =====================================================================

def get_gpu_info() -> dict[str, Any]:
    """Query GPU name, VRAM (binary GiB), and compute capability without initializing a CUDA context."""
    info: dict[str, Any] = {
        "available": False,
        "name": "CPU",
        "vram_gib": 0.0,
        "compute_cap": 0.0,
        "sm": "none",
        "driver": "unknown",
    }
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(handle)
        if isinstance(name, bytes):
            name = name.decode("utf-8", errors="replace")
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
        drv = pynvml.nvmlSystemGetDriverVersion()
        if isinstance(drv, bytes):
            drv = drv.decode("utf-8", errors="replace")
        info.update(
            {
                "available": True,
                "name": name,
                "vram_gib": round(mem.total / (1024 ** 3), 2),
                "compute_cap": float(f"{major}.{minor}"),
                "sm": f"sm_{major}{minor}",
                "driver": drv,
            }
        )
        pynvml.nvmlShutdown()
        return info
    except Exception:
        pass

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,compute_cap,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 4:
                cc = float(parts[2])
                major, minor = parts[2].split(".")
                info.update(
                    {
                        "available": True,
                        "name": parts[0],
                        "vram_gib": round(float(parts[1]) / 1024.0, 2),
                        "compute_cap": cc,
                        "sm": f"sm_{major}{minor}",
                        "driver": parts[3],
                    }
                )
    except Exception:
        pass
    return info


def get_gpu_vram_used_gib() -> float:
    """Return current GPU memory used in binary GiB via pynvml (no subprocess fork)."""
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        used = pynvml.nvmlDeviceGetMemoryInfo(handle).used / (1024 ** 3)
        pynvml.nvmlShutdown()
        return used
    except Exception:
        return 0.0


# =====================================================================
# Quadratic VRAM Estimator, Depth-Aware Sorting & Deadlock-Free Runner
# =====================================================================

def estimate_vram_gib(tokens: int, base_gib: float = 6.0, quad_coeff: float = 1.16e-5) -> float:
    """Empirical quadratic peak VRAM model (binary GiB): base_gib + quad_coeff * N^2."""
    return base_gib + quad_coeff * (max(tokens, 1) ** 2)


def plan_worker_count(
    jobs: list[dict[str, Any]],
    total_vram_gib: float,
    allow_multi_worker: bool = True,
    max_workers: int = 2,
    base_gib: float = 6.0,
    quad_coeff: float = 1.16e-5,
) -> int:
    """Decide how many persistent workers can safely share the GPU.

    Always uses 1 worker if any job is >= 1,000 tokens or total VRAM < 70 GiB.
    Clamped to >= 1 so scheduling can never deadlock.
    """
    if not allow_multi_worker or len(jobs) < 2 or total_vram_gib < 70.0:
        return 1
    max_tok = max(j.get("tokens", 0) for j in jobs)
    if max_tok >= 1000:
        return 1
    est_per_worker = estimate_vram_gib(max_tok, base_gib=base_gib, quad_coeff=quad_coeff) * 1.25
    fits = int((total_vram_gib * 0.85) // max(est_per_worker, 1.0))
    return max(1, min(max_workers, fits, len(jobs)))


def run_process_with_timeout(
    cmd: list[str],
    env: dict[str, str] | None = None,
    cwd: str | None = None,
    timeout_sec: int = 3600,
    tail_lines: int = 60,
    suppress_patterns: tuple[str, ...] = (),
) -> tuple[int, list[str]]:
    """Run a command with shell=False, real timeout (killing process group), and tail capture."""
    tail: deque[str] = deque(maxlen=tail_lines)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
        cwd=cwd,
        start_new_session=True,
    )

    def _reader() -> None:
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.rstrip("\n")
            tail.append(line)
            if not any(pat in line for pat in suppress_patterns):
                print(line, flush=True)
        proc.stdout.close()

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    try:
        rc = proc.wait(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=10)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        t.join(timeout=5)
        tail.append(f"[TIMEOUT] Process exceeded {timeout_sec}s and was terminated.")
        return -1, list(tail)
    t.join(timeout=10)
    return rc, list(tail)


# =====================================================================
# A3M Sanitization, Depth Cap, and msa_manifest.json Per-Chain Reuse
# =====================================================================

def sanitize_a3m_text(raw_text: str) -> str:
    """Strip NUL bytes and ragged rows so alignments match query width cleanly."""
    text = raw_text.replace("\x00", "")
    lines = text.splitlines()
    out: list[str] = []
    query_len: int | None = None
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith(">"):
            header = line
            seq_parts: list[str] = []
            i += 1
            while i < len(lines) and not lines[i].startswith(">"):
                s = lines[i].strip()
                if s:
                    seq_parts.append(s)
                i += 1
            seq = "".join(seq_parts)
            if not seq:
                continue
            aligned_len = sum(1 for ch in seq if not ch.islower())
            if query_len is None:
                query_len = aligned_len
                out.append(header)
                out.append(seq)
            elif aligned_len == query_len:
                out.append(header)
                out.append(seq)
        else:
            i += 1
    return "\n".join(out) + ("\n" if out else "")


def truncate_a3m_text(raw_text: str, depth_cap: str | int | None) -> str:
    """Truncate sanitized A3M text to at most `depth_cap` total sequences (query + homologs)."""
    clean = sanitize_a3m_text(raw_text)
    if depth_cap is None or str(depth_cap).strip().lower() in ("", "none", "0"):
        return clean
    cap = int(depth_cap)
    if cap <= 0:
        return clean
    out: list[str] = []
    count = 0
    lines = clean.splitlines()
    i = 0
    while i < len(lines) and count < cap:
        if lines[i].startswith(">"):
            out.append(lines[i])
            if i + 1 < len(lines):
                out.append(lines[i + 1])
            count += 1
            i += 2
        else:
            i += 1
    return "\n".join(out) + ("\n" if out else "")


def resolve_msa_root(
    msa_folder: str,
    drive_base: str = "/content/drive/MyDrive",
    extract_dir: str = "/content/msa_extracted",
) -> str:
    """Resolve a local/Drive MSA folder or .zip archive (fixing the .zip.zip bug)."""
    raw = (msa_folder or "").strip()
    if not raw:
        return ""
    candidates = [raw]
    if not os.path.isabs(raw):
        candidates.append(os.path.join("/content", raw))
        candidates.append(os.path.join(drive_base, raw))

    for cand in candidates:
        if os.path.isdir(cand):
            return cand
        zip_cand = cand if cand.endswith(".zip") else f"{cand}.zip"
        if os.path.isfile(zip_cand):
            os.makedirs(extract_dir, exist_ok=True)
            with zipfile.ZipFile(zip_cand, "r") as zf:
                zf.extractall(extract_dir)
            entries = [e for e in os.listdir(extract_dir) if not e.startswith("__MACOSX")]
            if len(entries) == 1 and os.path.isdir(os.path.join(extract_dir, entries[0])):
                return os.path.join(extract_dir, entries[0])
            return extract_dir
    return ""


_MSA_INDEX_CACHE: dict[str, dict[str, Any]] = {}


def _load_msa_library_index(msa_root: str) -> dict[str, Any]:
    """Load and cache msa_manifest.json (and legacy manifest.json / individual/ filenames)."""
    base_dir = os.path.normpath(msa_root)
    if os.path.basename(base_dir) in ("paired", "individual"):
        base_dir = os.path.dirname(base_dir)
    if base_dir in _MSA_INDEX_CACHE:
        return _MSA_INDEX_CACHE[base_dir]

    ind_dir = os.path.join(base_dir, "individual")
    paired_dir = os.path.join(base_dir, "paired")
    by_hash: dict[str, dict[str, Any]] = {}
    by_canonical_name: dict[str, str] = {}

    def _canon(s: str) -> str:
        return re.sub(r"[^a-z0-9]", "", s.lower())

    # 1. Primary live Drive library schema: msa_manifest.json ({sha256: {"filename": ..., ...}})
    m_path = os.path.join(base_dir, "msa_manifest.json")
    if os.path.isfile(m_path):
        try:
            data = json.load(open(m_path, encoding="utf-8"))
            if isinstance(data, dict):
                for sha, rec in data.items():
                    if not isinstance(rec, dict):
                        continue
                    fname = rec.get("filename", "")
                    if not fname:
                        continue
                    cand = fname if os.path.isabs(fname) else os.path.join(ind_dir, fname)
                    if os.path.isfile(cand):
                        by_hash[sha] = {
                            "path": cand,
                            "n_homologs": int(rec.get("n_homologs", 0)),
                        }
        except Exception:
            pass

    # 2. Secondary manifest.json support (if created by v2 layout)
    m2_path = os.path.join(base_dir, "manifest.json")
    if os.path.isfile(m2_path):
        try:
            data2 = json.load(open(m2_path, encoding="utf-8"))
            for sha, rec in data2.get("sequences", {}).items():
                if sha in by_hash:
                    continue
                rel = rec.get("individual_a3m", "")
                cand = rel if os.path.isabs(rel) else os.path.join(base_dir, rel)
                if os.path.isfile(cand):
                    by_hash[sha] = {
                        "path": cand,
                        "n_homologs": max(0, int(rec.get("num_seqs", 1)) - 1),
                    }
        except Exception:
            pass

    # 3. Scan individual/ for name fallback (strips copy suffixes on lookup)
    if os.path.isdir(ind_dir):
        for fn in sorted(os.listdir(ind_dir)):
            if fn.endswith(".a3m"):
                stem = fn[:-4]
                by_canonical_name[_canon(stem)] = os.path.join(ind_dir, fn)

    idx = {
        "base_dir": base_dir,
        "ind_dir": ind_dir,
        "paired_dir": paired_dir,
        "by_hash": by_hash,
        "by_canonical_name": by_canonical_name,
    }
    _MSA_INDEX_CACHE[base_dir] = idx
    return idx


def find_precomputed_msas_for_job(
    job: dict[str, Any], msa_root: str
) -> tuple[dict[str, dict[str, str]], dict[str, Any]]:
    """Resolve pre-computed MSAs PER CHAIN via sequence hash (msa_manifest.json), then chain name.

    Returns:
      (msa_map keyed by seq_sha256 -> {'unpaired': path, 'paired': path, 'source': str, 'depth': int},
       summary dict with {'matched': int, 'total': int, 'use_library': bool, 'missing': list[str]})
    A job reuses the library whenever >= 1 protein chain resolves; missing chains get
    query-only stubs instead of sending the entire complex online.
    """
    prot_ents = [e for e in job["entities"] if e["type"] == "protein"]
    if not prot_ents:
        return {}, {"matched": 0, "total": 0, "use_library": False, "missing": []}
    if not msa_root or not os.path.isdir(msa_root):
        return {}, {
            "matched": 0,
            "total": len(prot_ents),
            "use_library": False,
            "missing": [e["user_name"] for e in prot_ents],
        }

    idx = _load_msa_library_index(msa_root)
    by_hash = idx["by_hash"]
    by_name = idx["by_canonical_name"]
    paired_dir = idx["paired_dir"]

    def _canon(s: str) -> str:
        return re.sub(r"[^a-z0-9]", "", s.lower())

    msa_map: dict[str, dict[str, str]] = {}
    missing: list[str] = []

    for ent in prot_ents:
        sha = ent["seq_sha256"]
        if sha in msa_map:
            continue
        uname = ent["user_name"]
        stripped_name = re.sub(r"_\d+$", "", uname)
        resolved_path = ""
        source = ""
        depth = 0

        if sha in by_hash:
            resolved_path = by_hash[sha]["path"]
            depth = by_hash[sha]["n_homologs"] + 1
            source = "hash"
        else:
            for cand_name in (uname, stripped_name):
                c_key = _canon(cand_name)
                if c_key in by_name:
                    resolved_path = by_name[c_key]
                    source = "name"
                    break

        paired_path = ""
        if os.path.isdir(paired_dir):
            for jn in (job["name"], job.get("raw_name", job["name"])):
                for cn in (uname, stripped_name):
                    p_cand = os.path.join(paired_dir, f"{jn}_{cn}_paired.a3m")
                    if os.path.isfile(p_cand):
                        paired_path = p_cand
                        break
                if paired_path:
                    break

        if not resolved_path and paired_path:
            resolved_path = paired_path
            source = "paired_fallback"

        if resolved_path:
            if depth == 0:
                try:
                    with open(resolved_path, "r", encoding="utf-8", errors="replace") as f:
                        depth = sum(1 for l in f if l.startswith(">"))
                except Exception:
                    depth = 1
            msa_map[sha] = {
                "unpaired": resolved_path,
                "paired": paired_path,
                "source": source,
                "depth": str(depth),
            }
        else:
            missing.append(uname)

    unique_prot_count = len({e["seq_sha256"] for e in prot_ents})
    matched = len(msa_map)
    return msa_map, {
        "matched": matched,
        "total": unique_prot_count,
        "use_library": matched > 0,
        "missing": missing,
    }


def preflight_msa_summary(jobs: list[dict[str, Any]], msa_root: str) -> dict[str, Any]:
    """Fast (~0.02 s) unconditional pre-flight check before fold 1."""
    t0 = time.time()
    full_reuse = 0
    partial_reuse = 0
    online_only = 0
    sample_lines: list[str] = []

    for job in jobs:
        _, stats = find_precomputed_msas_for_job(job, msa_root)
        if stats["total"] == 0:
            continue
        if stats["matched"] == stats["total"]:
            full_reuse += 1
        elif stats["matched"] > 0:
            partial_reuse += 1
            if len(sample_lines) < 10:
                sample_lines.append(
                    f"  [PARTIAL] {job['name']}: {stats['matched']}/{stats['total']} chains matched; missing {stats['missing']} -> query-only stub"
                )
        else:
            online_only += 1
            if len(sample_lines) < 10:
                sample_lines.append(
                    f"  [ONLINE]  {job['name']}: 0/{stats['total']} chains in library -> online search"
                )

    elapsed = time.time() - t0
    if msa_root:
        print(
            f"MSA pre-flight ({elapsed:.2f}s): {full_reuse} full-reuse, "
            f"{partial_reuse} partial-reuse, {online_only} online-only (library: {msa_root})"
        )
        for line in sample_lines:
            print(line)
        if full_reuse == 0 and partial_reuse == 0 and online_only > 0:
            print("  [WARN] Zero chains matched your msa_folder. Check the folder path before waiting on online searches.")
    return {
        "full_reuse": full_reuse,
        "partial_reuse": partial_reuse,
        "online_only": online_only,
    }


def sort_jobs_depth_aware(jobs: list[dict[str, Any]], msa_root: str = "") -> list[dict[str, Any]]:
    """Order jobs largest-first by combined pair + MSA cost: tokens**2 + 0.5 * msa_depth * tokens."""
    def _cost(job: dict[str, Any]) -> float:
        tok = job.get("tokens", 1)
        max_depth = 0
        if msa_root:
            msa_map, _ = find_precomputed_msas_for_job(job, msa_root)
            if msa_map:
                max_depth = max(int(v.get("depth", 0)) for v in msa_map.values())
        return float(tok * tok) + 0.5 * float(max_depth) * float(tok)

    return sorted(jobs, key=_cost, reverse=True)


def convert_a3m_to_boltz_csv(
    unpaired_a3m: str, out_csv: str, paired_a3m: str = "", depth_cap: str | int | None = None
) -> str:
    """Convert A3M file(s) into Boltz-2 CSV format (key,sequence) preserving pairing keys."""
    rows: list[tuple[int, str]] = []
    seen_seqs: set[str] = set()

    def _iter_a3m(path: str, cap: str | int | None = None):
        if not path or not os.path.isfile(path):
            return
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            txt = truncate_a3m_text(f.read(), cap)
        cur_seq: list[str] = []
        for line in txt.splitlines():
            if line.startswith(">"):
                if cur_seq:
                    yield "".join(cur_seq)
                    cur_seq = []
            else:
                cur_seq.append(line.strip())
        if cur_seq:
            yield "".join(cur_seq)

    paired_seqs = list(_iter_a3m(paired_a3m))
    unpaired_seqs = list(_iter_a3m(unpaired_a3m, depth_cap))
    if not unpaired_seqs and not paired_seqs:
        raise ValueError(f"Empty A3M input: {unpaired_a3m}")

    query = unpaired_seqs[0] if unpaired_seqs else paired_seqs[0]
    rows.append((0, query))
    seen_seqs.add(query)

    for idx, seq in enumerate(paired_seqs[1:], start=1):
        if seq and seq not in seen_seqs:
            rows.append((idx, seq))
            seen_seqs.add(seq)

    for seq in unpaired_seqs[1:]:
        if seq and seq not in seen_seqs:
            rows.append((-1, seq))
            seen_seqs.add(seq)

    with open(out_csv, "w", encoding="utf-8") as f:
        f.write("key,sequence\n")
        for key, seq in rows:
            f.write(f"{key},{seq}\n")
    return out_csv


# =====================================================================
# Optional Complexes-Only Autopurge (Default OFF; Monomers Never Purged)
# =====================================================================

def maybe_autopurge_complex(
    job_dir: str,
    is_complex: bool,
    enabled: bool = False,
    pae_threshold: float = 2.0,
) -> bool:
    """Delete coordinate files (.cif/.pdb) for complexes whose best min inter-chain PAE >= threshold.

    Monomers are never purged. All confidence JSONs and ipSAE tables are preserved.
    """
    if not enabled or not is_complex or not os.path.isdir(job_dir):
        return False

    best_min_inter_pae: float | None = None
    for root, _, files in os.walk(job_dir):
        for fn in files:
            if not fn.endswith(".json") or "summary" in fn.lower():
                continue
            fp = os.path.join(root, fn)
            try:
                data = json.load(open(fp, encoding="utf-8"))
                pae = data.get("token_pair_pae") or data.get("pae")
                chains = data.get("token_chain_ids")
                if not pae or not chains or len(pae) != len(chains):
                    continue
                import numpy as np

                pae_arr = np.asarray(pae, dtype=float)
                ch_arr = np.asarray(chains)
                inter_mask = ch_arr[:, None] != ch_arr[None, :]
                if inter_mask.any():
                    val = float(pae_arr[inter_mask].min())
                    if best_min_inter_pae is None or val < best_min_inter_pae:
                        best_min_inter_pae = val
            except Exception:
                continue

    if best_min_inter_pae is not None and best_min_inter_pae >= pae_threshold:
        removed = 0
        for root, _, files in os.walk(job_dir):
            for fn in files:
                if fn.endswith((".cif", ".mmcif", ".pdb")):
                    os.remove(os.path.join(root, fn))
                    removed += 1
        if removed:
            print(
                f"  [AUTOPURGE] Removed {removed} coordinate file(s) from {os.path.basename(job_dir)} "
                f"(best min inter-chain PAE {best_min_inter_pae:.2f} A >= {pae_threshold:.2f} A; scores kept)."
            )
            return True
    return False


# =====================================================================
# Zipped Compile-Cache Helpers (JAX XLA / Triton only; NEVER model weights)
# =====================================================================

def restore_zipped_cache(drive_zip: str, local_dir: str) -> bool:
    """Restore a zipped JAX/Triton compile cache from Drive onto fast local SSD."""
    os.makedirs(local_dir, exist_ok=True)
    if not drive_zip or not os.path.isfile(drive_zip):
        return False
    try:
        with zipfile.ZipFile(drive_zip, "r") as zf:
            zf.extractall(local_dir)
        size_mb = os.path.getsize(drive_zip) / (1024 ** 2)
        print(f"Restored compile cache from Drive ({size_mb:.1f} MB): {os.path.basename(drive_zip)}")
        return True
    except Exception as exc:
        print(f"[Cache warning] Could not restore {drive_zip}: {exc}")
        return False


def save_zipped_cache(local_dir: str, drive_zip: str, max_gb: float = 2.0) -> bool:
    """Pack a local JAX/Triton compile cache into a single Drive zip (avoids FUSE small-file tax)."""
    if not drive_zip or not os.path.isdir(local_dir):
        return False
    total_bytes = sum(
        os.path.getsize(os.path.join(r, fn))
        for r, _, fs in os.walk(local_dir)
        for fn in fs
    )
    if total_bytes == 0:
        return False
    if total_bytes > max_gb * (1024 ** 3):
        print(f"[Cache note] Compile cache ({total_bytes / (1024**3):.2f} GB) exceeds {max_gb} GB cap; skipping Drive save.")
        return False
    import tempfile

    tmp_zip = os.path.join(tempfile.gettempdir(), os.path.basename(drive_zip))
    with zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for r, _, fs in os.walk(local_dir):
            for fn in sorted(fs):
                fp = os.path.join(r, fn)
                zf.write(fp, os.path.relpath(fp, local_dir))
    os.makedirs(os.path.dirname(drive_zip), exist_ok=True)
    shutil.copy2(tmp_zip, drive_zip)
    print(f"Saved compile cache to Drive ({os.path.getsize(tmp_zip) / (1024**2):.1f} MB): {os.path.basename(drive_zip)}")
    return True


# =====================================================================
# ColabFold MMseqs2 API Client (Fixed mode + multi-A3M concatenation)
# =====================================================================

class ColabFoldMSAClient:
    """Clean client for api.colabfold.com that extracts ALL .a3m files and strips NUL bytes."""

    def __init__(self, host_url: str = "https://api.colabfold.com", user_agent: str = "ColabAllAtomFolding/2.0"):
        self.host_url = host_url.rstrip("/")
        self.headers = {"User-Agent": user_agent}

    @staticmethod
    def _parse_retry_after(header_val: str | None, default: int = 30) -> int:
        if not header_val:
            return default
        try:
            return max(5, min(300, int(float(header_val))))
        except ValueError:
            return default

    def search(
        self,
        sequence: str,
        mode: str = "env",
        max_poll_sec: int = 600,
    ) -> tuple[str, str]:
        """Submit a sequence to ColabFold MMseqs2 and return (unpaired_a3m_text, raw_uniref_text)."""
        import requests

        valid_modes = {"env", "all", "env-pair", "pair", "env-nofilter", "nofilter"}
        api_mode = mode if mode in valid_modes else "env"
        payload = {"q": f">101\n{sequence.strip().upper()}\n", "mode": api_mode}

        ticket_id = None
        for _ in range(5):
            resp = requests.post(
                f"{self.host_url}/ticket/msa",
                data=payload,
                headers=self.headers,
                timeout=60,
            )
            if resp.status_code == 429:
                time.sleep(self._parse_retry_after(resp.headers.get("Retry-After"), 30))
                continue
            resp.raise_for_status()
            data = resp.json()
            status = data.get("status", "")
            if status in ("RATELIMIT", "MAINTENANCE"):
                time.sleep(20)
                continue
            ticket_id = data.get("id")
            if ticket_id:
                break
            time.sleep(5)
        if not ticket_id:
            raise RuntimeError("ColabFold API failed to return a ticket ID after retries.")

        deadline = time.time() + max_poll_sec
        poll_interval = 3.0
        while time.time() < deadline:
            try:
                st_resp = requests.get(
                    f"{self.host_url}/ticket/{ticket_id}",
                    headers=self.headers,
                    timeout=30,
                )
                if st_resp.status_code == 429:
                    time.sleep(self._parse_retry_after(st_resp.headers.get("Retry-After"), 15))
                    continue
                st_data = st_resp.json()
            except Exception:
                time.sleep(5)
                continue
            status = st_data.get("status", "")
            if status == "COMPLETE":
                break
            if status in ("ERROR", "UNKNOWN"):
                raise RuntimeError(f"ColabFold MSA job {ticket_id} failed with status={status}")
            time.sleep(poll_interval)
            poll_interval = min(10.0, poll_interval * 1.25)
        else:
            raise TimeoutError(f"ColabFold MSA job {ticket_id} timed out after {max_poll_sec}s.")

        dl = requests.get(
            f"{self.host_url}/result/download/{ticket_id}",
            headers=self.headers,
            timeout=120,
        )
        dl.raise_for_status()

        uniref_text = ""
        other_a3ms: list[str] = []
        with tarfile.open(fileobj=io.BytesIO(dl.content), mode="r:gz") as tar:
            for member in sorted(tar.getmembers(), key=lambda m: m.name):
                if not member.isfile() or not member.name.endswith(".a3m"):
                    continue
                if "pair" in os.path.basename(member.name).lower():
                    continue
                fobj = tar.extractfile(member)
                if fobj is None:
                    continue
                txt = sanitize_a3m_text(fobj.read().decode("utf-8", errors="replace"))
                if "uniref" in os.path.basename(member.name).lower():
                    uniref_text = txt
                else:
                    other_a3ms.append(txt)

        if not uniref_text and not other_a3ms:
            fallback = f">101\n{sequence.strip().upper()}\n"
            return fallback, fallback

        primary = uniref_text or other_a3ms[0]
        extras = other_a3ms if uniref_text else other_a3ms[1:]
        merged_lines = [l for l in primary.splitlines() if l.strip()]
        for extra in extras:
            el = [l for l in extra.splitlines() if l.strip()]
            if len(el) > 2:
                merged_lines.extend(el[2:])
        merged = "\n".join(merged_lines) + "\n"
        return merged, (uniref_text or merged)


# =====================================================================
# Background Zip Export & Single-Pass ipSAE (ipsae_png=False default)
# =====================================================================

class BackgroundExporter:
    """Zip completed job directories and copy to Drive off the GPU critical path."""

    def __init__(self, drive_dir: str = "", zip_dir: str = "/content/zips", max_workers: int = 2):
        self.drive_dir = drive_dir
        self.zip_dir = zip_dir
        os.makedirs(self.zip_dir, exist_ok=True)
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
        self._futures: list[concurrent.futures.Future] = []

    def submit_job(self, job_name: str, source_dir: str, extra_files: list[str] | None = None) -> None:
        fut = self._pool.submit(self._zip_and_copy, job_name, source_dir, extra_files or [])
        self._futures.append(fut)

    def _zip_and_copy(self, job_name: str, source_dir: str, extra_files: list[str]) -> str:
        zip_path = os.path.join(self.zip_dir, f"{job_name}_results.zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            added: set[str] = set()
            if os.path.isdir(source_dir):
                for root, _, files in os.walk(source_dir):
                    for fn in sorted(files):
                        fp = os.path.join(root, fn)
                        if os.path.abspath(fp) == os.path.abspath(zip_path):
                            continue
                        arc = os.path.relpath(fp, source_dir)
                        if arc not in added:
                            zf.write(fp, arc)
                            added.add(arc)
            for ef in extra_files:
                if ef and os.path.isfile(ef):
                    arc = os.path.basename(ef)
                    if arc not in added:
                        zf.write(ef, arc)
                        added.add(arc)
        if self.drive_dir and os.path.isdir(self.drive_dir):
            shutil.copy2(zip_path, os.path.join(self.drive_dir, os.path.basename(zip_path)))
        return zip_path

    def wait_all(self) -> list[str]:
        paths: list[str] = []
        for fut in concurrent.futures.as_completed(self._futures):
            try:
                paths.append(fut.result())
            except Exception as exc:
                print(f"[Export warning] {exc}")
        self._pool.shutdown(wait=True)
        return paths


def run_ipsae_batch_once(
    run_dir: str,
    backend: str,
    ipsae_bin: str = "ipsae-batch",
    drive_dir: str = "",
    ipsae_png: bool = False,
) -> bool:
    """Run ipSAE_batch ONCE across the dedicated run directory using all CPU cores.

    `ipsae_png` defaults to False (PNG rendering accounts for ~75% of ipSAE CPU time).
    """
    if not os.path.isdir(run_dir):
        return False
    out_dir = os.path.join(run_dir, "ipsae_analysis")
    os.makedirs(out_dir, exist_ok=True)
    cores = max(1, os.cpu_count() or 2)
    cmd = [
        ipsae_bin,
        run_dir,
        "--backend",
        backend,
        "--output_dir",
        out_dir,
        "--cores",
        str(cores),
    ]
    if ipsae_png:
        cmd.append("--png")
    print(f"\nRunning single-pass ipSAE_batch ({backend}, {cores} cores, png={ipsae_png}) on {run_dir}...")
    rc, tail = run_process_with_timeout(cmd, timeout_sec=1800)
    if rc != 0:
        print(f"[ipSAE warning] Exited with code {rc}:")
        for line in tail[-15:]:
            print("  ", line)
        return False
    if drive_dir and os.path.isdir(drive_dir):
        summary_zip = os.path.join(run_dir, "ipsae_batch_summary.zip")
        with zipfile.ZipFile(summary_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            for root, _, files in os.walk(out_dir):
                for fn in sorted(files):
                    fp = os.path.join(root, fn)
                    zf.write(fp, os.path.relpath(fp, out_dir))
        shutil.copy2(summary_zip, os.path.join(drive_dir, os.path.basename(summary_zip)))
        print(f"Copied ipSAE summary to Drive: {os.path.join(drive_dir, os.path.basename(summary_zip))}")
    return True
