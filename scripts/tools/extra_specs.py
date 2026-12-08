"""Per-tool 6-cell specifications for ColabFold (AF2/AF2-multimer) and OpenDDE."""

from __future__ import annotations

from .folding_common import (
    UV_BOOTSTRAP_SNIPPET,
    make_header_cell,
    make_processor_cell,
    make_upload_cell,
)


# =====================================================================
# 7. COLABFOLD (AlphaFold2 / AF2-Multimer, protein-only, JAX XLA cache)
# =====================================================================

def build_colabfold_cells(ref_code: str, csv_code: str, runtime_code: str) -> list[tuple[str, str]]:
    cell0 = make_header_cell(
        title="ColabFold: AlphaFold2 & AF2-Multimer Structure Prediction",
        notebook_relpath="Colab_ColabFold/ColabFold.ipynb",
        description=(
            "Batch protein monomer and multimer structure prediction using **ColabFold** "
            "(AlphaFold2 / AlphaFold-Multimer v3). Uses the official `colabfold[alphafold-minus-jax]` "
            "recipe reusing Colab's pre-installed GPU JAX (zero kernel restart), single-load directory "
            "batching, zipped JAX XLA compile-cache persistence on Drive, per-chain `msa_manifest.json` "
            "reuse, and single-pass `ipSAE_batch` scoring."
        ),
        gpu_note="Runs on all Colab GPUs (T4 15 GB, L4 24 GB, A100 40–80 GB, H100 80 GB, G4 Blackwell 96 GB). Protein-only: ligands, ions, DNA, RNA, and modifications are skipped with a warning.",
        citation_block=(
            "```bibtex\n"
            "@article{mirdita2022colabfold,\n"
            "  title={ColabFold: making protein folding accessible to all},\n"
            "  author={Mirdita, M. and Sch{\\\"u}tze, K. and Moriwaki, Y. and Heo, L. and Ovchinnikov, S. and Steinegger, M.},\n"
            "  journal={Nature Methods},\n"
            "  volume={19},\n"
            "  number={6},\n"
            "  pages={679--682},\n"
            "  year={2022}\n"
            "}\n"
            "```"
        ),
    )

    cell1 = make_upload_cell("ColabFold_Results")

    cell2 = (
        "#@title Cell 2: Install ColabFold (Official `alphafold-minus-jax` Recipe, Zero Restart)\n"
        "#@markdown Reuses Colab's pre-installed GPU JAX (avoids conflicting JAX/TensorFlow stacks) and applies the official TensorFlow `.so` crash fix.\n"
        "force_reinstall = False  #@param {type:\"boolean\"}\n"
        + UV_BOOTSTRAP_SNIPPET
        + """
READY_FILE = "/content/.colabfold_ready.json"
gpu_info = get_quick_gpu_info()
print(f"GPU: {gpu_info['name']} | {gpu_info['vram_gib']} GiB | {gpu_info['sm']} | Driver {gpu_info['driver']}")
if not gpu_info["available"]:
    raise RuntimeError("No NVIDIA GPU detected. Switch Colab Runtime to GPU.")

global_settings = globals().get("global_settings", {})
global_settings["gpu_info"] = gpu_info

if os.path.isfile(READY_FILE) and shutil.which("colabfold_batch") and not force_reinstall:
    with open(READY_FILE) as f:
        ready = json.load(f)
    print(f"ColabFold already ready (JAX {ready.get('jax_version', 'unknown')}).")
    global_settings["env_ready"] = ready
else:
    run_checked([
        sys.executable, "-m", "pip", "install", "-q", "--no-warn-conflicts",
        "colabfold[alphafold-minus-jax] @ git+https://github.com/sokrypton/ColabFold",
        "nvidia-ml-py", "requests",
        "git+https://github.com/JKourelis/ipSAE_batch.git",
    ])
    # Official ColabFold fix for broken TensorFlow sobol/tflite shared libraries on Colab
    subprocess.run(
        "rm -f /usr/local/lib/python3.*/dist-packages/tensorflow/core/kernels/libtfkernel_sobol_op.so "
        "/usr/local/lib/python3.*/dist-packages/tensorflow/lite/python/*/*.so",
        shell=True, check=False,
    )
    jax_ver_proc = subprocess.run(
        [sys.executable, "-c", "import jax; print(jax.__version__, ','.join(str(d) for d in jax.devices()))"],
        capture_output=True, text=True, timeout=60,
    )
    jax_info = jax_ver_proc.stdout.strip() if jax_ver_proc.returncode == 0 else "unknown"
    jax_ver = jax_info.split()[0] if jax_info else "unknown"
    print(f"Verified ColabFold + JAX: {jax_info}")

    ready = {
        "tool": "colabfold",
        "colabfold_bin": shutil.which("colabfold_batch") or "colabfold_batch",
        "ipsae_bin": shutil.which("ipsae-batch") or "ipsae-batch",
        "jax_version": jax_ver,
        "gpu": gpu_info,
    }
    with open(READY_FILE, "w", encoding="utf-8") as f:
        json.dump(ready, f, indent=2)
    global_settings["env_ready"] = ready
    print("ColabFold setup complete (no kernel restart required).")
"""
    )

    cell3 = make_processor_cell("ColabFold", ref_code, csv_code, runtime_code)

    cell4 = """#@title Cell 4: Configure ColabFold Prediction Parameters
model_type = "auto"  #@param ["auto", "alphafold2_multimer_v3", "alphafold2_ptm"]
#@markdown > `auto`: uses `alphafold2_multimer_v3` for complexes and `alphafold2_ptm` for monomers (`ptm` means predicted-TM confidence, not PTMs).
num_models = 5  #@param {type:"integer"}
num_recycles = 3  #@param {type:"integer"}
num_seeds = 1  #@param {type:"integer"}
msa_depth_cap = "none"  #@param ["none", "256", "512", "1024", "2048"]
#@markdown > Caps MSA depth via `--max-seq` / `--max-extra-seq` (cuts VRAM and runtime on deep alignments).
use_msa = True  #@param {type:"boolean"}
enable_ipsae = True  #@param {type:"boolean"}
ipsae_png = False  #@param {type:"boolean"}
#@markdown > `ipsae_png` is off by default (PNG rendering accounts for ~75% of ipSAE CPU time).
skip_existing = True  #@param {type:"boolean"}

global_settings["config"] = {
    "model_type": model_type,
    "num_models": int(num_models),
    "num_recycles": int(num_recycles),
    "num_seeds": int(num_seeds),
    "msa_depth_cap": msa_depth_cap,
    "use_msa": bool(use_msa),
    "enable_ipsae": bool(enable_ipsae),
    "ipsae_png": bool(ipsae_png),
    "skip_existing": bool(skip_existing),
}
print("ColabFold config:", json.dumps(global_settings["config"], indent=2))
"""

    cell5 = """#@title Cell 5: Run Single-Load ColabFold Batch, Zipped XLA Cache & ipSAE
import json
import os
import re
import time

ready = global_settings["env_ready"]
cfg = global_settings["config"]
jobs = global_settings["jobs"]
gpu = ready["gpu"]
drive_dir = global_settings.get("drive_output_dir", "")
cache_dir = global_settings.get("drive_cache_dir", "")

run_id = time.strftime("colabfold_%Y%m%d_%H%M%S")
run_dir = f"/content/runs/{run_id}"
in_a3m_dir = os.path.join(run_dir, "inputs_precomp")
in_fa_dir = os.path.join(run_dir, "inputs_online")
out_dir = os.path.join(run_dir, "predictions")
local_jax_cache = "/content/jax_cache"
for d in (in_a3m_dir, in_fa_dir, out_dir, local_jax_cache):
    os.makedirs(d, exist_ok=True)

# Restore zipped JAX XLA compile cache from Drive (avoids 30-55% recompile penalty per session)
gpu_slug = re.sub(r"[^A-Za-z0-9]+", "_", gpu["name"]).strip("_")
jax_cache_zip = os.path.join(cache_dir, f"{gpu_slug}_jax{ready.get('jax_version', 'x')}_cf.zip") if cache_dir else ""
if jax_cache_zip:
    restore_zipped_cache(jax_cache_zip, local_jax_cache)

msa_root = resolve_msa_root(global_settings.get("msa_folder", ""))

# Filter completed & drop non-protein entities cleanly with warning
active_jobs = []
for job in jobs:
    if cfg["skip_existing"] and drive_dir and os.path.isfile(os.path.join(drive_dir, f"{job['name']}_results.zip")):
        print(f"  [SKIP] {job['name']} already archived in Drive.")
        continue
    prots = [e for e in job["entities"] if e["type"] == "protein"]
    non_prots = [e["user_name"] for e in job["entities"] if e["type"] != "protein"]
    if non_prots:
        print(f"  [WARN] {job['name']}: ColabFold is protein-only; dropping non-protein entities {non_prots}.")
    if not prots:
        print(f"  [SKIP] {job['name']}: no protein chains remain.")
        continue
    active_jobs.append(job)

if not active_jobs:
    print("All jobs already completed.")
else:
    if msa_root:
        preflight_msa_summary(active_jobs, msa_root)
    active_jobs = sort_jobs_depth_aware(active_jobs, msa_root)

    def _build_complex_a3m(job: dict, msa_map: dict, depth_cap: str) -> str:
        prots = [e for e in job["entities"] if e["type"] == "protein"]
        lengths = [len(e["sequence"]) for e in prots]
        copies = [e["copies"] for e in prots]
        header_line = f"#{','.join(str(x) for x in lengths)}\\t{','.join(str(c) for c in copies)}"
        query_concat = "".join(e["sequence"] for e in prots)
        lines = [header_line, ">101", query_concat]
        total_len = sum(lengths)
        offset = 0
        for ent, seq_len in zip(prots, lengths):
            sha = ent["seq_sha256"]
            info = msa_map.get(sha)
            if info and os.path.isfile(info["unpaired"]):
                txt = truncate_a3m_text(open(info["unpaired"], encoding="utf-8", errors="replace").read(), depth_cap)
                recs = [l for l in txt.splitlines() if l.strip()]
                for i in range(2, len(recs), 2):
                    if i + 1 >= len(recs):
                        break
                    h, s = recs[i], recs[i + 1]
                    padded = ("-" * offset) + s + ("-" * (total_len - offset - seq_len))
                    lines.append(h)
                    lines.append(padded)
            offset += seq_len
        return "\\n".join(lines) + "\\n"

    precomp_count = 0
    online_count = 0
    for job in active_jobs:
        prots = [e for e in job["entities"] if e["type"] == "protein"]
        msa_map, stats = find_precomputed_msas_for_job(job, msa_root) if (msa_root and cfg["use_msa"]) else ({}, {"use_library": False})
        if stats["use_library"] or (not cfg["use_msa"]):
            a3m_txt = _build_complex_a3m(job, msa_map if cfg["use_msa"] else {}, cfg["msa_depth_cap"])
            with open(os.path.join(in_a3m_dir, f"{job['name']}.a3m"), "w", encoding="utf-8") as f:
                f.write(a3m_txt)
            precomp_count += 1
        else:
            expanded = []
            for ent in prots:
                expanded.extend([ent["sequence"]] * ent["copies"])
            with open(os.path.join(in_fa_dir, f"{job['name']}.fasta"), "w", encoding="utf-8") as f:
                f.write(f">{job['name']}\\n{':'.join(expanded)}\\n")
            online_count += 1

    env = os.environ.copy()
    env["JAX_COMPILATION_CACHE_DIR"] = local_jax_cache

    def _run_cf_dir(label: str, src_dir: str, n_jobs: int) -> None:
        if n_jobs == 0:
            return
        cmd = [
            ready["colabfold_bin"],
            src_dir,
            out_dir,
            "--model-type", cfg["model_type"],
            "--num-models", str(cfg["num_models"]),
            "--num-recycle", str(cfg["num_recycles"]),
            "--num-seeds", str(cfg["num_seeds"]),
        ]
        if cfg["msa_depth_cap"] != "none" and str(cfg["msa_depth_cap"]).isdigit():
            cap = int(cfg["msa_depth_cap"])
            cmd.extend(["--max-seq", str(min(cap, 512)), "--max-extra-seq", str(cap)])
        if not cfg["use_msa"]:
            cmd.extend(["--msa-mode", "single_sequence"])
        print(f"\\nLaunching single-load colabfold_batch '{label}' ({n_jobs} job(s))...")
        rc, tail = run_process_with_timeout(cmd, env=env, timeout_sec=7200)
        if rc != 0:
            print(f"[ERROR] colabfold_batch '{label}' exited {rc}. Tail:")
            for l in tail[-20:]:
                print("  ", l)

    t_start = time.time()
    _run_cf_dir("precomp", in_a3m_dir, precomp_count)
    _run_cf_dir("online", in_fa_dir, online_count)

    # Organize outputs per job for clean ZIP export and ipSAE_batch
    exporter = BackgroundExporter(drive_dir=drive_dir, zip_dir=os.path.join(run_dir, "zips"))
    for job in active_jobs:
        jdir = os.path.join(out_dir, job["name"])
        os.makedirs(jdir, exist_ok=True)
        moved = 0
        for fn in list(os.listdir(out_dir)):
            fp = os.path.join(out_dir, fn)
            if os.path.isfile(fp) and fn.startswith(f"{job['name']}_"):
                shutil.move(fp, os.path.join(jdir, fn))
                moved += 1
        if moved:
            with open(os.path.join(jdir, "chain_map.json"), "w", encoding="utf-8") as f:
                json.dump(job["chain_map"], f, indent=2)
            exporter.submit_job(job["name"], jdir)
    exported = exporter.wait_all()

    if jax_cache_zip:
        save_zipped_cache(local_jax_cache, jax_cache_zip, max_gb=2.0)

    if cfg["enable_ipsae"]:
        run_ipsae_batch_once(out_dir, backend="colabfold", ipsae_bin=ready["ipsae_bin"], drive_dir=drive_dir, ipsae_png=cfg["ipsae_png"])

    print(f"\\nColabFold batch complete in {time.time() - t_start:.1f}s. Exported {len(exported)} archive(s).")
"""

    return [
        ("markdown", cell0),
        ("code", cell1),
        ("code", cell2),
        ("code", cell3),
        ("code", cell4),
        ("code", cell5),
    ]


# =====================================================================
# 8. OPENDDE (Aureka opendde_v1 / opendde_abag + opt-in uplifting)
# =====================================================================

def build_opendde_cells(ref_code: str, csv_code: str, runtime_code: str) -> list[tuple[str, str]]:
    cell0 = make_header_cell(
        title="OpenDDE: All-Atom Biomolecular Structure Prediction",
        notebook_relpath="Colab_OpenDDE/OpenDDE.ipynb",
        description=(
            "Batch all-atom structure prediction using Aureka Research's **OpenDDE** (`opendde_v1` general "
            "and `opendde_abag` antibody–antigen checkpoints, Apache 2.0) with isolated `uv` setup, "
            "persistent multi-entry JSON batching, live cuEquivariance kernel probing, per-chain "
            "`msa_manifest.json` reuse, `msa_depth_cap`, optional complexes-only `autopurge`, "
            "optional `uplifting-biomolecular-modeling` acceleration, and single-pass `ipSAE_batch` scoring."
        ),
        gpu_note="L4 24 GB (small complexes), A100 40–80 GB, H100 80 GB, G4 Blackwell 96 GB. T4 15 GB lacks cuEquivariance (`sm_75`).",
        citation_block=(
            "```bibtex\n"
            "@misc{aureka2026opendde,\n"
            "  title={OpenDDE: Open-Source All-Atom Biomolecular Structure Prediction},\n"
            "  author={{Aureka Research}},\n"
            "  year={2026},\n"
            "  url={https://github.com/aurekaresearch/OpenDDE}\n"
            "}\n"
            "```"
        ),
    )

    cell1 = make_upload_cell("OpenDDE_Results")

    cell2 = (
        "#@title Cell 2: Install OpenDDE & Verify GPU Kernels (Zero Restart)\n"
        "#@markdown Installs `opendde[gpu]` into `/opt/fold-venvs/opendde` using `uv` and runs a 2-second cuEquivariance CUDA kernel smoke test.\n"
        "install_uplifting = True  #@param {type:\"boolean\"}\n"
        "force_reinstall = False  #@param {type:\"boolean\"}\n"
        + UV_BOOTSTRAP_SNIPPET
        + """
READY_FILE = "/content/.opendde_ready.json"
VENV_DIR = "/opt/fold-venvs/opendde"
VENV_PY = f"{VENV_DIR}/bin/python"
VENV_OPENDDE = f"{VENV_DIR}/bin/opendde"
UPLIFT_DIR = "/opt/uplifting"

gpu_info = get_quick_gpu_info()
print(f"GPU: {gpu_info['name']} | {gpu_info['vram_gib']} GiB | {gpu_info['sm']} | Driver {gpu_info['driver']}")
if not gpu_info["available"]:
    raise RuntimeError("No NVIDIA GPU detected. Switch Colab Runtime to GPU.")
if gpu_info["compute_cap"] < 8.0:
    raise RuntimeError(f"OpenDDE requires compute capability >= 8.0 (L4, A100, H100, or G4). Detected {gpu_info['name']} ({gpu_info['sm']}).")

global_settings = globals().get("global_settings", {})
global_settings["gpu_info"] = gpu_info

if os.path.isfile(READY_FILE) and os.path.isfile(VENV_PY) and not force_reinstall:
    with open(READY_FILE) as f:
        ready = json.load(f)
    print(f"OpenDDE environment already ready (triatt={ready['kernels']['triatt']}, trimul={ready['kernels']['trimul']}, uplifting={ready['uplifting_installed']}).")
    global_settings["env_ready"] = ready
else:
    uv_bin = ensure_uv()
    if not shutil.which("kalign") or not shutil.which("hmmsearch"):
        run_checked(["apt-get", "update", "-qq"])
        run_checked(["apt-get", "install", "-y", "-qq", "kalign", "hmmer"])

    if force_reinstall and os.path.isdir(VENV_DIR):
        shutil.rmtree(VENV_DIR)
    if not os.path.isdir(VENV_DIR):
        run_checked([uv_bin, "venv", "--python", "3.12", VENV_DIR])

    run_checked([
        uv_bin, "pip", "install", "--python", VENV_PY,
        "torch==2.7.1", "torchvision==0.22.1", "torchaudio==2.7.1",
        "--index-url", "https://download.pytorch.org/whl/cu128",
    ])
    run_checked([
        uv_bin, "pip", "install", "--python", VENV_PY,
        "opendde[gpu]", "ninja>=1.11", "nvidia-ml-py", "requests",
        "git+https://github.com/JKourelis/ipSAE_batch.git",
    ])
    nvidia_ld = discover_nvidia_ld_path(VENV_PY)

    uplifting_ok = False
    if install_uplifting and gpu_info["compute_cap"] in (8.0, 9.0, 10.0, 12.0):
        try:
            if not os.path.isdir(UPLIFT_DIR):
                run_checked([
                    "git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                    "https://github.com/anthropics/uplifting-biomolecular-modeling.git",
                    UPLIFT_DIR,
                ])
                run_checked(["git", "-C", UPLIFT_DIR, "sparse-checkout", "set", "common", "opendde"])
            else:
                run_checked(["git", "-C", UPLIFT_DIR, "sparse-checkout", "add", "common", "opendde"])
            run_checked([uv_bin, "pip", "install", "--python", VENV_PY, "--no-deps", "-e", f"{UPLIFT_DIR}/common/opt_core"])
            run_checked([uv_bin, "pip", "install", "--python", VENV_PY, "--no-deps", "-e", f"{UPLIFT_DIR}/opendde/opt"])
            uplifting_ok = True
            print("Installed uplifting-biomolecular-modeling (opendde + opt_core).")
        except Exception as exc:
            print(f"[Uplifting warning] Could not install uplifting kit ({exc}); stock OpenDDE remains active.")

    probe_snippet = '''
import json, torch
res = {"triatt": False, "trimul": False, "error": ""}
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
dev = torch.device("cuda:0")
try:
    from cuequivariance_ops_torch import triangle_attention
    q = torch.randn((1, 1, 4, 128, 32), device=dev, dtype=dtype)
    k = torch.randn((1, 1, 4, 128, 32), device=dev, dtype=dtype)
    v = torch.randn((1, 1, 4, 128, 32), device=dev, dtype=dtype)
    b = torch.zeros((1, 1, 4, 128, 128), device=dev, dtype=dtype)
    m = torch.ones((1, 1, 1, 128), device=dev, dtype=torch.bool)
    out = triangle_attention(q, k, v, b, m, scale=32 ** -0.5)
    torch.cuda.synchronize()
    res["triatt"] = bool(torch.isfinite(out[0] if isinstance(out, tuple) else out).all().item())
except Exception as e:
    res["error"] += f"triatt:{e}; "
try:
    from cuequivariance_ops_torch import triangle_multiplicative_update
    x = torch.randn((1, 128, 128, 64), device=dev, dtype=dtype)
    mask = torch.ones((1, 128, 128), device=dev, dtype=dtype)
    w_p = torch.randn((128, 64), device=dev, dtype=dtype) * 0.02
    w_g = torch.randn((128, 64), device=dev, dtype=dtype) * 0.02
    w_o = torch.randn((64, 64), device=dev, dtype=dtype) * 0.02
    w_n = torch.ones((64,), device=dev, dtype=dtype)
    b_n = torch.zeros((64,), device=dev, dtype=dtype)
    out = triangle_multiplicative_update(
        x, direction="outgoing", mask=mask,
        norm_in_weight=w_n, norm_in_bias=b_n,
        p_in_weight=w_p, g_in_weight=w_g,
        norm_out_weight=w_n, norm_out_bias=b_n,
        p_out_weight=w_o, g_out_weight=w_o,
    )
    torch.cuda.synchronize()
    res["trimul"] = bool(torch.isfinite(out).all().item())
except Exception as e:
    res["error"] += f"trimul:{e}; "
print(json.dumps(res))
'''
    p_env = os.environ.copy()
    p_env["PATH"] = f"{VENV_DIR}/bin:{p_env.get('PATH', '')}".rstrip(":")
    if nvidia_ld:
        p_env["LD_LIBRARY_PATH"] = f"{nvidia_ld}:{p_env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    p_env["CUEQ_TRIMUL_FALLBACK_THRESHOLD"] = "0"
    p_env["CUEQ_TRIATTN_FALLBACK_THRESHOLD"] = "0"
    pr = subprocess.run([VENV_PY, "-c", probe_snippet], capture_output=True, text=True, timeout=60, env=p_env)
    kernels = json.loads(pr.stdout.strip().splitlines()[-1]) if (pr.returncode == 0 and pr.stdout.strip()) else {"triatt": False, "trimul": False, "error": pr.stderr[-250:]}
    print(f"cuEquivariance smoke test: triatt={kernels['triatt']}, trimul={kernels['trimul']}")
    if kernels.get("error"):
        print(f"  Kernel notes: {kernels['error']}")

    ready = {
        "tool": "opendde",
        "venv_dir": VENV_DIR,
        "venv_python": VENV_PY,
        "opendde_bin": VENV_OPENDDE,
        "ipsae_bin": f"{VENV_DIR}/bin/ipsae-batch",
        "nvidia_ld_path": nvidia_ld,
        "uplifting_installed": uplifting_ok,
        "kernels": kernels,
        "gpu": gpu_info,
    }
    with open(READY_FILE, "w", encoding="utf-8") as f:
        json.dump(ready, f, indent=2)
    global_settings["env_ready"] = ready
    print("OpenDDE setup complete (no kernel restart required).")
"""
    )

    cell3 = make_processor_cell("OpenDDE", ref_code, csv_code, runtime_code)

    cell4 = """#@title Cell 4: Configure OpenDDE Prediction Parameters
model_name = "opendde_v1"  #@param ["opendde_v1", "opendde_abag"]
optimization_mode = "auto"  #@param ["auto", "off", "exact", "fast", "big"]
num_cycles = 10  #@param {type:"integer"}
diffusion_steps = 200  #@param {type:"integer"}
diffusion_samples = 5  #@param {type:"integer"}
seeds = "101"  #@param {type:"string"}
dtype = "bf16"  #@param ["bf16", "fp32"]
use_msa = True  #@param {type:"boolean"}
msa_depth_cap = "none"  #@param ["none", "256", "512", "1024", "2048"]
autopurge = False  #@param {type:"boolean"}
#@markdown > Complexes only: deletes coordinates when best min inter-chain PAE >= threshold while keeping scores and ipSAE. Monomers are never purged.
autopurge_pae_threshold = 2.0  #@param {type:"number"}
enable_ipsae = True  #@param {type:"boolean"}
ipsae_png = False  #@param {type:"boolean"}
skip_existing = True  #@param {type:"boolean"}
allow_multi_worker = True  #@param {type:"boolean"}

global_settings["config"] = {
    "model_name": model_name,
    "optimization_mode": optimization_mode,
    "num_cycles": int(num_cycles),
    "diffusion_steps": int(diffusion_steps),
    "diffusion_samples": int(diffusion_samples),
    "seeds": seeds.strip() or "101",
    "dtype": dtype,
    "use_msa": bool(use_msa),
    "msa_depth_cap": msa_depth_cap,
    "autopurge": bool(autopurge),
    "autopurge_pae_threshold": float(autopurge_pae_threshold),
    "enable_ipsae": bool(enable_ipsae),
    "ipsae_png": bool(ipsae_png),
    "skip_existing": bool(skip_existing),
    "allow_multi_worker": bool(allow_multi_worker),
}
print("OpenDDE config:", json.dumps(global_settings["config"], indent=2))
"""

    cell5 = """#@title Cell 5: Run Persistent OpenDDE Batch, Autopurge, Export & ipSAE
import concurrent.futures
import json
import os
import shutil
import time

ready = global_settings["env_ready"]
cfg = global_settings["config"]
jobs = global_settings["jobs"]
gpu = ready["gpu"]
drive_dir = global_settings.get("drive_output_dir", "")

run_id = time.strftime("opendde_%Y%m%d_%H%M%S")
run_dir = f"/content/runs/{run_id}"
out_dir = os.path.join(run_dir, "predictions")
msa_stage_dir = os.path.join(run_dir, "staged_msas")
os.makedirs(out_dir, exist_ok=True)
os.makedirs(msa_stage_dir, exist_ok=True)

msa_root = resolve_msa_root(global_settings.get("msa_folder", ""))

active_jobs = []
for job in jobs:
    if cfg["skip_existing"] and drive_dir and os.path.isfile(os.path.join(drive_dir, f"{job['name']}_results.zip")):
        print(f"  [SKIP] {job['name']} already archived in Drive.")
        continue
    active_jobs.append(job)

if not active_jobs:
    print("All jobs already completed.")
else:
    if msa_root:
        preflight_msa_summary(active_jobs, msa_root)
    active_jobs = sort_jobs_depth_aware(active_jobs, msa_root)

    precomp_entries = []
    online_entries = []
    for job in active_jobs:
        msa_map, stats = find_precomputed_msas_for_job(job, msa_root) if (msa_root and cfg["use_msa"]) else ({}, {"use_library": False})
        if stats["use_library"]:
            staged = {}
            for ent in job["entities"]:
                if ent["type"] != "protein":
                    continue
                sha = ent["seq_sha256"]
                if sha in staged:
                    continue
                stub_p = os.path.join(msa_stage_dir, f"{job['name']}_{sha[:10]}_paired.a3m")
                with open(stub_p, "w", encoding="utf-8") as sf:
                    sf.write(f">{ent['user_name']}\\n{ent['sequence']}\\n")
                if sha in msa_map:
                    u_dst = os.path.join(msa_stage_dir, f"{job['name']}_{sha[:10]}_unpaired.a3m")
                    raw_u = open(msa_map[sha]["unpaired"], encoding="utf-8", errors="replace").read()
                    with open(u_dst, "w", encoding="utf-8") as uf:
                        uf.write(truncate_a3m_text(raw_u, cfg["msa_depth_cap"]))
                    staged[sha] = {"unpaired": u_dst, "paired": stub_p}
                else:
                    staged[sha] = {"unpaired": stub_p, "paired": stub_p}
            precomp_entries.append((job, to_protenix_json_entry(job, msa_map=staged)))
        else:
            online_entries.append((job, to_protenix_json_entry(job, msa_map=None)))

    env = os.environ.copy()
    env["PATH"] = f"{ready['venv_dir']}/bin:{env.get('PATH', '')}".rstrip(":")
    if ready.get("nvidia_ld_path"):
        env["LD_LIBRARY_PATH"] = f"{ready['nvidia_ld_path']}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    env["OPENDDE_ROOT_DIR"] = "/content/opendde-data"
    env["LAYERNORM_TYPE"] = "torch"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["CUEQ_TRIMUL_FALLBACK_THRESHOLD"] = "0"
    env["CUEQ_TRIATTN_FALLBACK_THRESHOLD"] = "0"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"

    trimul_kernel = "cuequivariance" if ready["kernels"].get("trimul") else "torch"
    triatt_kernel = "cuequivariance" if ready["kernels"].get("triatt") else "torch"

    opt_mode = cfg["optimization_mode"]
    if opt_mode == "auto":
        opt_mode = "fast" if (ready.get("uplifting_installed") and gpu["compute_cap"] in (8.0, 9.0, 10.0)) else "off"
    if opt_mode != "off" and not ready.get("uplifting_installed"):
        opt_mode = "off"

    def _run_chunk(label: str, items: list, use_online: bool) -> int:
        batch_json = os.path.join(run_dir, f"{label}.json")
        with open(batch_json, "w", encoding="utf-8") as f:
            json.dump([e for _, e in items], f, indent=2)
        args = [
            "-i", batch_json,
            "-o", out_dir,
            "-n", cfg["model_name"],
            "-s", cfg["seeds"],
            "-c", str(cfg["num_cycles"]),
            "-p", str(cfg["diffusion_steps"]),
            "-e", str(cfg["diffusion_samples"]),
            "--dtype", cfg["dtype"],
            "--trimul_kernel", trimul_kernel,
            "--triatt_kernel", triatt_kernel,
            "--need_atom_confidence", "true",
            "--use_msa", "true" if (use_online and cfg["use_msa"]) else "false",
            "--use_template", "false",
        ]
        if opt_mode != "off" and shutil.which("opendde-opt", path=f"{ready['venv_dir']}/bin"):
            cmd = [f"{ready['venv_dir']}/bin/opendde-opt", "pred", "--mode", opt_mode, *args]
            print(f"\\nLaunching persistent uplifting OpenDDE batch '{label}' ({len(items)} job(s), mode={opt_mode})...")
            rc, _ = run_process_with_timeout(cmd, env=env, timeout_sec=7200)
            if rc == 0:
                return 0
            print(f"[Uplifting fallback] Exited with code {rc}; running stock persistent OpenDDE batch.")

        cmd = [ready["opendde_bin"], "pred", *args]
        print(f"\\nLaunching persistent OpenDDE batch '{label}' ({len(items)} job(s), trimul={trimul_kernel}, triatt={triatt_kernel})...")
        rc, tail = run_process_with_timeout(cmd, env=env, timeout_sec=7200)
        if rc != 0:
            print(f"[ERROR] OpenDDE chunk '{label}' failed (rc={rc}). Tail:")
            for l in tail[-20:]:
                print("  ", l)
        return rc

    t_start = time.time()
    groups = []
    if precomp_entries:
        groups.append(("precomp", precomp_entries, False))
    if online_entries:
        groups.append(("online", online_entries, True))

    for g_label, g_items, use_online in groups:
        n_workers = plan_worker_count(
            [j for j, _ in g_items],
            gpu["vram_gib"],
            allow_multi_worker=cfg["allow_multi_worker"] and (not use_online),
            max_workers=2,
        )
        if n_workers == 1:
            _run_chunk(g_label, g_items, use_online)
        else:
            shards = [g_items[i::n_workers] for i in range(n_workers)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
                futs = [pool.submit(_run_chunk, f"{g_label}_w{i+1}", s, use_online) for i, s in enumerate(shards) if s]
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()

    if cfg["enable_ipsae"]:
        run_ipsae_batch_once(out_dir, backend="protenix", ipsae_bin=ready["ipsae_bin"], drive_dir=drive_dir, ipsae_png=cfg["ipsae_png"])

    exporter = BackgroundExporter(drive_dir=drive_dir, zip_dir=os.path.join(run_dir, "zips"))
    for job in active_jobs:
        jdir = os.path.join(out_dir, job["name"])
        if os.path.isdir(jdir):
            is_complex = len(job["chain_map"]) > 1
            maybe_autopurge_complex(
                jdir,
                is_complex=is_complex,
                enabled=cfg["autopurge"],
                pae_threshold=cfg["autopurge_pae_threshold"],
            )
            with open(os.path.join(jdir, "chain_map.json"), "w", encoding="utf-8") as f:
                json.dump(job["chain_map"], f, indent=2)
            exporter.submit_job(job["name"], jdir)
    exported = exporter.wait_all()

    print(f"\\nOpenDDE batch complete in {time.time() - t_start:.1f}s. Exported {len(exported)} archive(s).")
"""

    return [
        ("markdown", cell0),
        ("code", cell1),
        ("code", cell2),
        ("code", cell3),
        ("code", cell4),
        ("code", cell5),
    ]
