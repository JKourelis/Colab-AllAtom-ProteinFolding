"""Per-tool 6-cell specifications for all six folding Colab notebooks."""

from __future__ import annotations

from .folding_common import (
    UV_BOOTSTRAP_SNIPPET,
    make_header_cell,
    make_processor_cell,
    make_upload_cell,
)


# =====================================================================
# 1. PROTENIX-V2 (2.0.0 + opt-in uplifting + sm_120 fixes)
# =====================================================================

def build_protenix_cells(ref_code: str, csv_code: str, runtime_code: str) -> list[tuple[str, str]]:
    cell0 = make_header_cell(
        title="Protenix-v2: Biomolecular Structure Prediction",
        notebook_relpath="Colab_Protenix/Protenix.ipynb",
        description=(
            "Batch structure prediction using ByteDance's Protenix-v2 (`464M`) and v1 (`Base` / `Mini`) models "
            "with single-load multi-job JSON batching, live cuEquivariance kernel probing, "
            "C-terminal carboxylate geometry repair, optional `uplifting-biomolecular-modeling` acceleration, "
            "and single-pass `ipSAE_batch` interface analysis."
        ),
        gpu_note="T4 15 GB (`protenix_mini`), L4 24 GB / A100 40–80 GB / H100 80 GB / G4 Blackwell 96 GB (`protenix-v2` and `Base`).",
        citation_block=(
            "```bibtex\n"
            "@article{zhang2026protenix,\n"
            "  title={Protenix-v1: Toward High-Accuracy Open-Source Biomolecular Structure Prediction},\n"
            "  author={Zhang, Y. and Gong, C. and Zhang, H. and others},\n"
            "  journal={bioRxiv},\n"
            "  year={2026},\n"
            "  doi={10.64898/2026.02.05.703733}\n"
            "}\n"
            "```"
        ),
    )

    cell1 = make_upload_cell("Protenix_Results")

    cell2 = (
        "#@title Cell 2: Install Protenix-v2 & Verify GPU Kernels (Zero Restart)\n"
        "#@markdown Installs Protenix-v2 (`2.0.0`) into `/opt/fold-venvs/protenix` using `uv` and runs a 2-second CUDA kernel smoke test.\n"
        "install_uplifting = True  #@param {type:\"boolean\"}\n"
        "#@markdown > Install Apache-2.0 `anthropics/uplifting-biomolecular-modeling` (`protenix_v2` kit + `opt_core`) on A100/H100/H200/B200/G4 GPUs.\n"
        "force_reinstall = False  #@param {type:\"boolean\"}\n"
        + UV_BOOTSTRAP_SNIPPET
        + """
READY_FILE = "/content/.protenix_ready.json"
VENV_DIR = "/opt/fold-venvs/protenix"
VENV_PY = f"{VENV_DIR}/bin/python"
VENV_PROTENIX = f"{VENV_DIR}/bin/protenix"
UPLIFT_DIR = "/opt/uplifting"

gpu_info = get_quick_gpu_info()
print(f"GPU: {gpu_info['name']} | {gpu_info['vram_gib']} GiB | {gpu_info['sm']} | Driver {gpu_info['driver']}")
if not gpu_info["available"]:
    raise RuntimeError("No NVIDIA GPU detected. Switch Colab Runtime to GPU.")

global_settings = globals().get("global_settings", {})
global_settings["gpu_info"] = gpu_info

if os.path.isfile(READY_FILE) and os.path.isfile(VENV_PY) and not force_reinstall:
    with open(READY_FILE) as f:
        ready = json.load(f)
    print(f"Protenix-v2 environment already ready (triatt={ready['kernels']['triatt']}, trimul={ready['kernels']['trimul']}, uplifting={ready['uplifting_installed']}).")
    global_settings["env_ready"] = ready
else:
    uv_bin = ensure_uv()

    # System tools required by Protenix templates/MSA utilities
    if not shutil.which("kalign") or not shutil.which("hmmsearch"):
        run_checked(["apt-get", "update", "-qq"])
        run_checked(["apt-get", "install", "-y", "-qq", "kalign", "hmmer"])

    if force_reinstall and os.path.isdir(VENV_DIR):
        shutil.rmtree(VENV_DIR)
    if not os.path.isdir(VENV_DIR):
        run_checked([uv_bin, "venv", "--python", "3.12", VENV_DIR])

    # Install PyTorch cu128 (supports T4 through Blackwell sm_120) + Protenix-v2 (commit 85767b8 with C-terminal O/OXT fix) + ipSAE_batch
    run_checked([
        uv_bin, "pip", "install", "--python", VENV_PY,
        "torch==2.7.1", "torchvision==0.22.1", "torchaudio==2.7.1",
        "--index-url", "https://download.pytorch.org/whl/cu128",
    ])
    try:
        run_checked([
            uv_bin, "pip", "install", "--python", VENV_PY,
            "git+https://github.com/bytedance/Protenix.git@85767b811c40ed46e73a9b39519cf6bfca8701ba",
            "ninja>=1.11", "nvidia-ml-py", "requests",
            "git+https://github.com/JKourelis/ipSAE_batch.git",
        ])
    except subprocess.CalledProcessError:
        run_checked([
            uv_bin, "pip", "install", "--python", VENV_PY,
            "protenix==2.0.0", "ninja>=1.11", "nvidia-ml-py", "requests",
            "git+https://github.com/JKourelis/ipSAE_batch.git",
        ])
    nvidia_ld = discover_nvidia_ld_path(VENV_PY)

    # Patch fast_layernorm for Blackwell sm_120 & install short-chain cuEquivariance hook
    patch_script = r'''
import glob, os, re, protenix

root = os.path.dirname(protenix.__file__)

# 1. Patch torch_ext_compile.py to include sm_120 (Blackwell)
for p in glob.glob(os.path.join(root, "**", "torch_ext_compile.py"), recursive=True):
    txt = open(p, "r", encoding="utf-8").read()
    if "120" not in txt and ("90" in txt or "89" in txt):
        txt2 = re.sub(r'("90"\\s*,\\s*"90"\\))', r'\\1, ("120", "120")', txt)
        if txt2 == txt:
            txt2 = txt.replace('"-gencode", "arch=compute_90,code=sm_90"', '"-gencode", "arch=compute_90,code=sm_90", "-gencode", "arch=compute_120,code=sm_120"')
        with open(p, "w", encoding="utf-8") as f:
            f.write(txt2)
        print("Patched fast_layernorm arch list:", p)

# 2. Install venv hook keeping short-chain cuEquivariance triangle_attention on native CUDA
site_pkgs = os.path.dirname(root)
hook_path = os.path.join(site_pkgs, "_protenix_colab_hooks.py")
hook_lines = [
    "def install_hooks():",
    "    try:",
    "        import cuequivariance_ops_torch as _cueq",
    "        if not getattr(_cueq, '_colab_triatt_wrapped', False):",
    "            _orig = _cueq.triangle_attention",
    "            def _wrapped_triatt(q, k, v, bias, mask, scale=1.0, return_aux=False, **kwargs):",
    "                if (not return_aux) and q.shape[-1] < 32 and q.shape[-2] <= 200:",
    "                    res = _orig(q, k, v, bias, mask, scale=scale, return_aux=True, **kwargs)",
    "                    return res[0] if isinstance(res, tuple) else res",
    "                return _orig(q, k, v, bias, mask, scale=scale, return_aux=return_aux, **kwargs)",
    "            _cueq.triangle_attention = _wrapped_triatt",
    "            _cueq._colab_triatt_wrapped = True",
    "    except Exception:",
    "        pass",
]
with open(hook_path, "w", encoding="utf-8") as f:
    f.write("\\n".join(hook_lines) + "\\n")
pth_path = os.path.join(site_pkgs, "_protenix_colab_hooks.pth")
with open(pth_path, "w", encoding="utf-8") as f:
    f.write("import _protenix_colab_hooks; _protenix_colab_hooks.install_hooks()\\n")
print("Installed isolated venv kernel hooks.")
'''
    run_checked([VENV_PY, "-c", patch_script])

    # Precompile fast_layernorm once so individual runs do not pay JIT latency
    build_env = os.environ.copy()
    build_env["PATH"] = f"{VENV_DIR}/bin:{build_env.get('PATH', '')}".rstrip(":")
    if nvidia_ld:
        build_env["LD_LIBRARY_PATH"] = f"{nvidia_ld}:{build_env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    build_env.update({"MAX_JOBS": "2", "OMP_NUM_THREADS": "1", "LAYERNORM_TYPE": "fast_layernorm"})
    if gpu_info["compute_cap"] >= 12.0:
        build_env["TORCH_CUDA_ARCH_LIST"] = "12.0+PTX"
    fln_res = subprocess.run([VENV_PY, "-c", "import protenix.model.layer_norm.layer_norm"], env=build_env, capture_output=True, text=True)
    if fln_res.returncode == 0:
        print("Precompiled fast_layer_norm_cuda_v2 cleanly.")
    else:
        print(f"[fast_layernorm warning] Precompile exited {fln_res.returncode}: {(fln_res.stderr or fln_res.stdout).strip()[-300:]}")

    # Optional uplifting-biomolecular-modeling (A100/H100/H200/B200/G4 only)
    uplifting_ok = False
    if install_uplifting and gpu_info["compute_cap"] in (8.0, 9.0, 10.0, 12.0):
        try:
            if not os.path.isdir(UPLIFT_DIR):
                run_checked([
                    "git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                    "https://github.com/anthropics/uplifting-biomolecular-modeling.git",
                    UPLIFT_DIR,
                ])
                run_checked(["git", "-C", UPLIFT_DIR, "sparse-checkout", "set", "common", "protenix_v2"])
            run_checked([uv_bin, "pip", "install", "--python", VENV_PY, "--no-deps", "-e", f"{UPLIFT_DIR}/common/opt_core"])
            run_checked([uv_bin, "pip", "install", "--python", VENV_PY, "--no-deps", "-e", f"{UPLIFT_DIR}/protenix_v2/opt"])
            uplifting_ok = True
            print("Installed uplifting-biomolecular-modeling (protenix_v2 + opt_core).")
        except Exception as exc:
            print(f"[Uplifting warning] Could not install uplifting kit ({exc}); stock Protenix-v2 remains active.")
    elif install_uplifting:
        print(f"Skipping uplifting on {gpu_info['name']} ({gpu_info['sm']}); using stock persistent Protenix-v2.")

    # Real 2-second CUDA smoke test for cuEquivariance kernels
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
    print(f"Kernel smoke test: triatt={kernels['triatt']}, trimul={kernels['trimul']}")
    if kernels.get("error"):
        print(f"  Kernel notes: {kernels['error']}")

    ready = {
        "tool": "protenix",
        "version": "2.0.0",
        "venv_dir": VENV_DIR,
        "venv_python": VENV_PY,
        "protenix_bin": VENV_PROTENIX,
        "ipsae_bin": f"{VENV_DIR}/bin/ipsae-batch",
        "nvidia_ld_path": nvidia_ld,
        "uplifting_installed": uplifting_ok,
        "kernels": kernels,
        "gpu": gpu_info,
    }
    with open(READY_FILE, "w", encoding="utf-8") as f:
        json.dump(ready, f, indent=2)
    global_settings["env_ready"] = ready
    print("Protenix-v2 setup complete (no kernel restart required).")
"""
    )

    cell3 = make_processor_cell("Protenix-v2", ref_code, csv_code, runtime_code)

    cell4 = """#@title Cell 4: Configure Protenix-v2 Prediction Parameters
model_name = "protenix-v2"  #@param ["protenix-v2", "protenix_base_default_v1.0.0", "protenix_mini_default_v1.0.0"]
optimization_mode = "auto"  #@param ["auto", "off", "exact", "fast", "big"]
#@markdown > `auto`: engages `uplifting` (`fast`) on A100/H100/H200/B200/G4 if installed, otherwise runs stock persistent batching. Use `big` for lowest VRAM on large complexes.
num_cycles = 10  #@param {type:"integer"}
diffusion_steps = 200  #@param {type:"integer"}
diffusion_samples = 1  #@param {type:"integer"}
seeds = "101"  #@param {type:"string"}
#@markdown > Comma-separated integer seeds (for example `101,102,103`).
dtype = "bf16"  #@param ["bf16", "fp32"]
use_msa = True  #@param {type:"boolean"}
msa_server_mode = "colabfold"  #@param ["colabfold", "protenix"]
msa_depth_cap = "none"  #@param ["none", "256", "512", "1024", "2048"]
#@markdown > Caps injected pre-computed MSA depth (`none` keeps full depth).
autopurge = False  #@param {type:"boolean"}
#@markdown > Complexes only: removes coordinates when best min inter-chain PAE >= threshold while keeping scores and ipSAE. Monomers are never purged.
autopurge_pae_threshold = 2.0  #@param {type:"number"}
enable_ipsae = True  #@param {type:"boolean"}
ipsae_png = False  #@param {type:"boolean"}
#@markdown > `ipsae_png` is off by default (PNG rendering accounts for ~75% of ipSAE CPU time).
skip_existing = True  #@param {type:"boolean"}
allow_multi_worker = True  #@param {type:"boolean"}
#@markdown > On 80–96 GB GPUs, splits batches of small complexes (<1,000 tokens) across 2 persistent workers.

gpu_info = global_settings.get("gpu_info", {})
if dtype == "bf16" and gpu_info.get("compute_cap", 8.0) < 8.0:
    print("Note: T4/V100 lacks native bf16; switching dtype to fp32.")
    dtype = "fp32"

global_settings["config"] = {
    "model_name": model_name,
    "optimization_mode": optimization_mode,
    "num_cycles": int(num_cycles),
    "diffusion_steps": int(diffusion_steps),
    "diffusion_samples": int(diffusion_samples),
    "seeds": seeds.strip() or "101",
    "dtype": dtype,
    "use_msa": bool(use_msa),
    "msa_server_mode": msa_server_mode,
    "msa_depth_cap": msa_depth_cap,
    "autopurge": bool(autopurge),
    "autopurge_pae_threshold": float(autopurge_pae_threshold),
    "enable_ipsae": bool(enable_ipsae),
    "ipsae_png": bool(ipsae_png),
    "skip_existing": bool(skip_existing),
    "allow_multi_worker": bool(allow_multi_worker),
}
print("Protenix-v2 config:", json.dumps(global_settings["config"], indent=2))
"""

    cell5 = """#@title Cell 5: Run Persistent Batch Folding, Export & Single-Pass ipSAE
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
cache_dir = global_settings.get("drive_cache_dir", "")

run_id = time.strftime("protenix_%Y%m%d_%H%M%S")
run_dir = f"/content/runs/{run_id}"
out_dir = os.path.join(run_dir, "predictions")
os.makedirs(out_dir, exist_ok=True)

# Resolve pre-computed MSAs (if supplied)
msa_root = resolve_msa_root(global_settings.get("msa_folder", ""))
if msa_root:
    print(f"Using pre-computed MSAs from: {msa_root}")

# Filter already completed jobs on Drive when skip_existing=True
active_jobs = []
for job in jobs:
    if cfg["skip_existing"] and drive_dir and os.path.isfile(os.path.join(drive_dir, f"{job['name']}_results.zip")):
        print(f"  [SKIP] {job['name']} already archived in Drive.")
        continue
    if job.get("pocket"):
        print(f"  [WARN] {job['name']}: pocket constraints are not supported by stock Protenix JSON and will be ignored.")
    active_jobs.append(job)

if not active_jobs:
    print("All jobs already completed.")
else:
    if msa_root:
        preflight_msa_summary(active_jobs, msa_root)
    active_jobs = sort_jobs_depth_aware(active_jobs, msa_root)

    # Per-chain MSA reuse (resolved chains supply full depth, missing chains get query-only stub)
    msa_stage_dir = os.path.join(run_dir, "staged_msas")
    os.makedirs(msa_stage_dir, exist_ok=True)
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

    # Build clean environment with kernel & thread settings (model weights stay on fast local SSD)
    env = os.environ.copy()
    env["PATH"] = f"{ready['venv_dir']}/bin:{env.get('PATH', '')}".rstrip(":")
    if ready.get("nvidia_ld_path"):
        env["LD_LIBRARY_PATH"] = f"{ready['nvidia_ld_path']}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    env["CUEQ_TRIMUL_FALLBACK_THRESHOLD"] = "0"
    env["CUEQ_TRIATTN_FALLBACK_THRESHOLD"] = "0"
    env["LAYERNORM_TYPE"] = "fast_layernorm"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MAX_JOBS"] = "2"
    local_triton_cache = "/content/triton_cache_protenix"
    os.makedirs(local_triton_cache, exist_ok=True)
    env["TRITON_CACHE_DIR"] = local_triton_cache
    triton_zip = os.path.join(cache_dir, f"protenix_triton_{gpu['sm']}.zip") if cache_dir else ""
    if triton_zip:
        restore_zipped_cache(triton_zip, local_triton_cache)

    trimul_kernel = "cuequivariance" if ready["kernels"].get("trimul") else "torch"
    triatt_kernel = "cuequivariance" if ready["kernels"].get("triatt") else "torch"

    # Decide uplifting mode
    opt_mode = cfg["optimization_mode"]
    if opt_mode == "auto":
        opt_mode = "fast" if (ready.get("uplifting_installed") and cfg["model_name"] == "protenix-v2" and gpu["compute_cap"] in (8.0, 9.0, 10.0, 12.0)) else "off"
    if opt_mode != "off" and not ready.get("uplifting_installed"):
        print("Uplifting kit not installed; running stock persistent Protenix-v2.")
        opt_mode = "off"

    # Verified Blackwell sm_120 (101 KiB SMEM) lever exclusions for uplifting
    if opt_mode != "off" and gpu["compute_cap"] >= 12.0:
        if opt_mode == "exact":
            env["MODEL_OPT_LEVERS_OFF"] = "blk2_block_path,blk2_chunked_exact"
        else:
            env["MODEL_OPT_LEVERS_OFF"] = "blk2_block_path,blk2_chunked_k2b,k2b_flash_triattention"
        print(f"Blackwell sm_120 uplifting guard active: MODEL_OPT_LEVERS_OFF={env['MODEL_OPT_LEVERS_OFF']}")

    def _run_batch_chunk(chunk_label: str, items: list[tuple[dict, dict]], use_online_msa: bool) -> int:
        batch_json = os.path.join(run_dir, f"{chunk_label}.json")
        with open(batch_json, "w", encoding="utf-8") as f:
            json.dump([e for _, e in items], f, indent=2)

        common_args = [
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
            "--use_msa", "true" if (use_online_msa and cfg["use_msa"]) else "false",
            "--msa_server_mode", cfg["msa_server_mode"],
            "--use_template", "false",
        ]

        if opt_mode != "off" and shutil.which("protenix-opt", path=f"{ready['venv_dir']}/bin"):
            cmd = [f"{ready['venv_dir']}/bin/protenix-opt", "pred", "--mode", opt_mode, *common_args]
            print(f"\\nLaunching persistent uplifting batch '{chunk_label}' ({len(items)} job(s), mode={opt_mode})...")
            rc, tail = run_process_with_timeout(cmd, env=env, timeout_sec=7200)
            if rc == 0:
                return 0
            if rc == 3:
                print(f"[Uplifting fallback] Kit declined activation on this GPU (exit 3); falling back to stock persistent batch.")
            else:
                print(f"[Uplifting warning] Exited with code {rc}; retrying chunk with stock Protenix.")

        cmd = [ready["protenix_bin"], "pred", *common_args]
        print(f"\\nLaunching persistent stock batch '{chunk_label}' ({len(items)} job(s), trimul={trimul_kernel}, triatt={triatt_kernel})...")
        rc, tail = run_process_with_timeout(cmd, env=env, timeout_sec=7200)
        if rc != 0:
            print(f"[ERROR] Chunk '{chunk_label}' failed (rc={rc}). Last output lines:")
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
            _run_batch_chunk(g_label, g_items, use_online)
        else:
            # Round-robin split into 2 balanced persistent workers
            shards = [g_items[i::n_workers] for i in range(n_workers)]
            print(f"Splitting {len(g_items)} small jobs across {n_workers} persistent workers.")
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
                futs = [
                    pool.submit(_run_batch_chunk, f"{g_label}_w{i+1}", shard, use_online)
                    for i, shard in enumerate(shards) if shard
                ]
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()

    if cfg["enable_ipsae"]:
        run_ipsae_batch_once(out_dir, backend="protenix", ipsae_bin=ready["ipsae_bin"], drive_dir=drive_dir, ipsae_png=cfg["ipsae_png"])

    # Optional complexes-only autopurge + background zip & Google Drive export
    exporter = BackgroundExporter(drive_dir=drive_dir, zip_dir=os.path.join(run_dir, "zips"))
    for job in active_jobs:
        jdir = os.path.join(out_dir, job["name"])
        if os.path.isdir(jdir):
            maybe_autopurge_complex(
                jdir,
                is_complex=(len(job["chain_map"]) > 1),
                enabled=cfg["autopurge"],
                pae_threshold=cfg["autopurge_pae_threshold"],
            )
            cmap_path = os.path.join(jdir, "chain_map.json")
            with open(cmap_path, "w", encoding="utf-8") as f:
                json.dump(job["chain_map"], f, indent=2)
            exporter.submit_job(job["name"], jdir)
    exported = exporter.wait_all()

    if triton_zip:
        save_zipped_cache(local_triton_cache, triton_zip, max_gb=2.0)

    print(f"\\nProtenix-v2 batch complete in {time.time() - t_start:.1f}s. Exported {len(exported)} archive(s).")
    if not drive_dir and exported:
        print(f"Local archives saved in: {os.path.join(run_dir, 'zips')}")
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
# 2. BOLTZ-2 (2.2.1 + cuEquivariance fix + split trimul + opt-in uplifting)
# =====================================================================

def build_boltz2_cells(ref_code: str, csv_code: str, runtime_code: str) -> list[tuple[str, str]]:
    cell0 = make_header_cell(
        title="Boltz-2: Biomolecular Structure & Affinity Prediction",
        notebook_relpath="Colab_Boltz2/Boltz2.ipynb",
        description=(
            "Batch structure and binding-affinity prediction using Boltz-2 (`2.2.1`, MIT license) with "
            "isolated `uv` installation (zero kernel restart), live cuEquivariance kernel probing, "
            "split `trimul`/`triatt` fallback on Blackwell, native directory single-load batching, "
            "optional `uplifting-biomolecular-modeling` acceleration, and single-pass `ipSAE_batch` analysis."
        ),
        gpu_note="T4 15 GB, L4 24 GB, A100 40–80 GB, H100 80 GB, G4 Blackwell 96 GB.",
        citation_block=(
            "```bibtex\n"
            "@article{passaro2025boltz2,\n"
            "  title={Boltz-2: Towards Accurate and Efficient Binding Affinity Prediction},\n"
            "  author={Passaro, S. and Corso, G. and Wohlwend, J. and others},\n"
            "  journal={bioRxiv},\n"
            "  year={2025},\n"
            "  doi={10.1101/2025.06.14.659707}\n"
            "}\n"
            "```"
        ),
    )

    cell1 = make_upload_cell("Boltz2_Results")

    cell2 = (
        "#@title Cell 2: Install Boltz-2 & Verify cuEquivariance Kernels (Zero Restart)\n"
        "#@markdown Installs `boltz[cuda]==2.2.1` into an isolated Python 3.12 `uv` environment (protects against Colab Python 3.13 / NumPy 2.x with zero kernel restart).\n"
        "install_uplifting = True  #@param {type:\"boolean\"}\n"
        "force_reinstall = False  #@param {type:\"boolean\"}\n"
        + UV_BOOTSTRAP_SNIPPET
        + """
READY_FILE = "/content/.boltz2_ready.json"
VENV_DIR = "/opt/fold-venvs/boltz2"
VENV_PY = f"{VENV_DIR}/bin/python"
VENV_BOLTZ = f"{VENV_DIR}/bin/boltz"
UPLIFT_DIR = "/opt/uplifting"

gpu_info = get_quick_gpu_info()
print(f"GPU: {gpu_info['name']} | {gpu_info['vram_gib']} GiB | {gpu_info['sm']} | Driver {gpu_info['driver']}")
if not gpu_info["available"]:
    raise RuntimeError("No NVIDIA GPU detected. Switch Colab Runtime to GPU.")

global_settings = globals().get("global_settings", {})
global_settings["gpu_info"] = gpu_info

if os.path.isfile(READY_FILE) and os.path.isfile(VENV_PY) and not force_reinstall:
    with open(READY_FILE) as f:
        ready = json.load(f)
    print(f"Boltz-2 environment already ready (triatt={ready['kernels']['triatt']}, trimul={ready['kernels']['trimul']}, uplifting={ready['uplifting_installed']}).")
    global_settings["env_ready"] = ready
else:
    uv_bin = ensure_uv()
    if force_reinstall and os.path.isdir(VENV_DIR):
        shutil.rmtree(VENV_DIR)
    if not os.path.isdir(VENV_DIR):
        run_checked([uv_bin, "venv", "--python", "3.12", VENV_DIR])

    # Boltz-2 requires numpy<2.0 and python<3.13; isolated uv venv keeps Colab's kernel untouched
    run_checked([
        uv_bin, "pip", "install", "--python", VENV_PY,
        "torch==2.10.0", "--index-url", "https://download.pytorch.org/whl/cu128",
    ])
    run_checked([
        uv_bin, "pip", "install", "--python", VENV_PY,
        "numpy==1.26.4", "boltz[cuda]==2.2.1", "ninja>=1.11", "nvidia-ml-py", "requests",
        "git+https://github.com/JKourelis/ipSAE_batch.git",
    ])
    nvidia_ld = discover_nvidia_ld_path(VENV_PY)

    # Cleanly patch boltz/model/layers/triangular_mult.py to allow disabling trimul independently of triatt
    patch_script = r'''
import inspect, boltz.model.layers.triangular_mult as tm

path = inspect.getsourcefile(tm)
txt = open(path, "r", encoding="utf-8").read()
if "BOLTZ_DISABLE_TRIMUL_KERNEL" not in txt:
    txt = "import os as _boltz_os\n" + txt
    txt = txt.replace(
        "if use_kernels:",
        "if use_kernels and not _boltz_os.environ.get('BOLTZ_DISABLE_TRIMUL_KERNEL'):",
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt)
    print("Patched split trimul gating in:", path)
'''
    run_checked([VENV_PY, "-c", patch_script])

    uplifting_ok = False
    if install_uplifting and gpu_info["compute_cap"] in (8.0, 9.0, 10.0, 12.0):
        try:
            if not os.path.isdir(UPLIFT_DIR):
                run_checked([
                    "git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                    "https://github.com/anthropics/uplifting-biomolecular-modeling.git",
                    UPLIFT_DIR,
                ])
                run_checked(["git", "-C", UPLIFT_DIR, "sparse-checkout", "set", "common", "boltz2"])
            else:
                run_checked(["git", "-C", UPLIFT_DIR, "sparse-checkout", "add", "common", "boltz2"])
            run_checked([uv_bin, "pip", "install", "--python", VENV_PY, "--no-deps", "-e", f"{UPLIFT_DIR}/common/opt_core"])
            run_checked([uv_bin, "pip", "install", "--python", VENV_PY, "--no-deps", "-e", f"{UPLIFT_DIR}/boltz2/opt"])
            uplifting_ok = True
            print("Installed uplifting-biomolecular-modeling (boltz2 + opt_core).")
        except Exception as exc:
            print(f"[Uplifting warning] Could not install uplifting kit ({exc}); stock Boltz-2 remains active.")

    # Real 2-second CUDA smoke test for triangle_attention and triangle_multiplicative_update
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
        "tool": "boltz2",
        "version": "2.2.1",
        "venv_dir": VENV_DIR,
        "venv_python": VENV_PY,
        "boltz_bin": VENV_BOLTZ,
        "ipsae_bin": f"{VENV_DIR}/bin/ipsae-batch",
        "nvidia_ld_path": nvidia_ld,
        "uplifting_installed": uplifting_ok,
        "kernels": kernels,
        "gpu": gpu_info,
    }
    with open(READY_FILE, "w", encoding="utf-8") as f:
        json.dump(ready, f, indent=2)
    global_settings["env_ready"] = ready
    print("Boltz-2 setup complete (no kernel restart required).")
"""
    )

    cell3 = make_processor_cell("Boltz-2", ref_code, csv_code, runtime_code)

    cell4 = """#@title Cell 4: Configure Boltz-2 Prediction Parameters
optimization_mode = "auto"  #@param ["auto", "off", "exact", "fast", "big"]
recycling_steps = 3  #@param {type:"integer"}
sampling_steps = 200  #@param {type:"integer"}
diffusion_samples = 1  #@param {type:"integer"}
seed = 42  #@param {type:"integer"}
msa_mode = "mmseqs2_uniref_env"  #@param ["mmseqs2_uniref_env", "single_sequence"]
msa_pairing_strategy = "greedy"  #@param ["greedy", "complete"]
use_potentials = False  #@param {type:"boolean"}
predict_affinity = False  #@param {type:"boolean"}
#@markdown > Writes YAML `properties: - affinity: binder: <ligand_chain>` for single-copy ligands.
affinity_binder = ""  #@param {type:"string"}
#@markdown > Optional ligand chain name for affinity prediction (defaults to the first single-copy ligand).
output_format = "mmcif"  #@param ["mmcif", "pdb"]
enable_ipsae = True  #@param {type:"boolean"}
ipsae_png = False  #@param {type:"boolean"}
skip_existing = True  #@param {type:"boolean"}
allow_multi_worker = True  #@param {type:"boolean"}

global_settings["config"] = {
    "optimization_mode": optimization_mode,
    "recycling_steps": int(recycling_steps),
    "sampling_steps": int(sampling_steps),
    "diffusion_samples": int(diffusion_samples),
    "seed": int(seed),
    "msa_mode": msa_mode,
    "msa_pairing_strategy": msa_pairing_strategy,
    "use_potentials": bool(use_potentials),
    "predict_affinity": bool(predict_affinity),
    "affinity_binder": affinity_binder.strip(),
    "output_format": output_format,
    "enable_ipsae": bool(enable_ipsae),
    "ipsae_png": bool(ipsae_png),
    "skip_existing": bool(skip_existing),
    "allow_multi_worker": bool(allow_multi_worker),
}
print("Boltz-2 config:", json.dumps(global_settings["config"], indent=2))
"""

    cell5 = """#@title Cell 5: Run Persistent Boltz-2 Batch, Export & Single-Pass ipSAE
import concurrent.futures
import json
import os
import shutil
import time
import yaml

ready = global_settings["env_ready"]
cfg = global_settings["config"]
jobs = global_settings["jobs"]
gpu = ready["gpu"]
drive_dir = global_settings.get("drive_output_dir", "")
cache_dir = global_settings.get("drive_cache_dir", "")

run_id = time.strftime("boltz2_%Y%m%d_%H%M%S")
run_dir = f"/content/runs/{run_id}"
out_dir = os.path.join(run_dir, "predictions")
csv_msa_dir = os.path.join(run_dir, "boltz_msa_csv")
os.makedirs(out_dir, exist_ok=True)
os.makedirs(csv_msa_dir, exist_ok=True)

msa_root = resolve_msa_root(global_settings.get("msa_folder", ""))
single_seq = cfg["msa_mode"] == "single_sequence"

active_jobs = []
for job in jobs:
    if cfg["skip_existing"] and drive_dir and os.path.isfile(os.path.join(drive_dir, f"{job['name']}_results.zip")):
        print(f"  [SKIP] {job['name']} already archived in Drive.")
        continue
    active_jobs.append(job)

if not active_jobs:
    print("All jobs already completed.")
else:
    if msa_root and not single_seq:
        preflight_msa_summary(active_jobs, msa_root)
    active_jobs = sort_jobs_depth_aware(active_jobs, msa_root)

    # Stage YAMLs grouped by whether online MSA server is needed (per-chain reuse)
    precomp_jobs = []
    online_jobs = []
    for job in active_jobs:
        msa_map, stats = find_precomputed_msas_for_job(job, msa_root) if (msa_root and not single_seq) else ({}, {"use_library": False})
        boltz_msa_paths = {}
        if stats["use_library"]:
            for ent in job["entities"]:
                if ent["type"] != "protein":
                    continue
                sha = ent["seq_sha256"]
                if sha in boltz_msa_paths:
                    continue
                if sha in msa_map:
                    info = msa_map[sha]
                    if info.get("paired") and os.path.isfile(info["paired"]):
                        out_csv = os.path.join(csv_msa_dir, f"{job['name']}_{sha[:12]}.csv")
                        boltz_msa_paths[sha] = convert_a3m_to_boltz_csv(info["unpaired"], out_csv, info["paired"])
                    else:
                        boltz_msa_paths[sha] = info["unpaired"]
                else:
                    boltz_msa_paths[sha] = "empty"
        doc = to_boltz2_yaml(
            job,
            msa_paths=boltz_msa_paths if boltz_msa_paths else None,
            single_sequence=single_seq,
            predict_affinity=cfg["predict_affinity"],
            affinity_binder=cfg["affinity_binder"],
        )
        if single_seq or stats["use_library"]:
            precomp_jobs.append((job, doc))
        else:
            online_jobs.append((job, doc))

    env = os.environ.copy()
    env["PATH"] = f"{ready['venv_dir']}/bin:{env.get('PATH', '')}".rstrip(":")
    if ready.get("nvidia_ld_path"):
        env["LD_LIBRARY_PATH"] = f"{ready['nvidia_ld_path']}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    env["CUEQ_TRIMUL_FALLBACK_THRESHOLD"] = "0"
    env["CUEQ_TRIATTN_FALLBACK_THRESHOLD"] = "0"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    local_triton_cache = "/content/triton_cache_boltz2"
    os.makedirs(local_triton_cache, exist_ok=True)
    env["TRITON_CACHE_DIR"] = local_triton_cache
    triton_zip = os.path.join(cache_dir, f"boltz2_triton_{gpu['sm']}.zip") if cache_dir else ""
    if triton_zip:
        restore_zipped_cache(triton_zip, local_triton_cache)

    # Split trimul vs triatt kernel control
    use_no_kernels = not ready["kernels"].get("triatt", False)
    if ready["kernels"].get("triatt", False) and not ready["kernels"].get("trimul", False):
        env["BOLTZ_DISABLE_TRIMUL_KERNEL"] = "1"
        print("Split kernel mode: cuEquivariance triangle_attention ON, PyTorch trimul fallback ON.")

    opt_mode = cfg["optimization_mode"]
    if opt_mode == "auto":
        opt_mode = "fast" if (ready.get("uplifting_installed") and gpu["compute_cap"] in (8.0, 9.0, 10.0)) else "off"
    if opt_mode != "off" and not ready.get("uplifting_installed"):
        opt_mode = "off"

    def _run_dir_chunk(chunk_label: str, items: list[tuple[dict, dict]], use_msa_server: bool) -> int:
        in_dir = os.path.join(run_dir, f"inputs_{chunk_label}")
        os.makedirs(in_dir, exist_ok=True)
        for job, doc in items:
            ypath = os.path.join(in_dir, f"{job['name']}.yaml")
            with open(ypath, "w", encoding="utf-8") as f:
                yaml.safe_dump(doc, f, sort_keys=False)

        args = [
            in_dir,
            "--out_dir", out_dir,
            "--model", "boltz2",
            "--recycling_steps", str(cfg["recycling_steps"]),
            "--sampling_steps", str(cfg["sampling_steps"]),
            "--diffusion_samples", str(cfg["diffusion_samples"]),
            "--seed", str(cfg["seed"]),
            "--output_format", cfg["output_format"],
            "--msa_pairing_strategy", cfg["msa_pairing_strategy"],
            "--write_full_pae",
            "--num_workers", "2",
            "--override",
        ]
        if use_msa_server:
            args.append("--use_msa_server")
        if cfg["use_potentials"]:
            args.append("--use_potentials")
        if use_no_kernels:
            args.append("--no_kernels")

        if opt_mode != "off" and shutil.which("boltz2-opt", path=f"{ready['venv_dir']}/bin"):
            cmd = [f"{ready['venv_dir']}/bin/boltz2-opt", "pred", "--mode", opt_mode, *args]
            print(f"\\nLaunching persistent uplifting Boltz-2 batch '{chunk_label}' ({len(items)} job(s), mode={opt_mode})...")
            rc, _ = run_process_with_timeout(cmd, env=env, timeout_sec=7200)
            if rc == 0:
                return 0
            print(f"[Uplifting fallback] Exited with code {rc}; running stock persistent Boltz-2 batch.")

        cmd = [ready["boltz_bin"], "predict", *args]
        print(f"\\nLaunching persistent Boltz-2 batch '{chunk_label}' ({len(items)} job(s), online_msa={use_msa_server}, no_kernels={use_no_kernels})...")
        rc, tail = run_process_with_timeout(cmd, env=env, timeout_sec=7200)
        if rc != 0:
            print(f"[ERROR] Boltz-2 chunk '{chunk_label}' failed (rc={rc}). Tail:")
            for l in tail[-20:]:
                print("  ", l)
        return rc

    t_start = time.time()
    groups = []
    if precomp_jobs:
        groups.append(("precomp", precomp_jobs, False))
    if online_jobs:
        groups.append(("online", online_jobs, True))

    for g_label, g_items, use_srv in groups:
        n_workers = plan_worker_count(
            [j for j, _ in g_items],
            gpu["vram_gib"],
            allow_multi_worker=cfg["allow_multi_worker"] and (not use_srv),
            max_workers=2,
        )
        if n_workers == 1:
            _run_dir_chunk(g_label, g_items, use_srv)
        else:
            shards = [g_items[i::n_workers] for i in range(n_workers)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
                futs = [pool.submit(_run_dir_chunk, f"{g_label}_w{i+1}", s, use_srv) for i, s in enumerate(shards) if s]
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()

    # Export each completed job directory asynchronously
    exporter = BackgroundExporter(drive_dir=drive_dir, zip_dir=os.path.join(run_dir, "zips"))
    for job in active_jobs:
        # Boltz directory batching writes to out_dir/boltz_results_inputs_*/predictions/<job_name>
        matched_dirs = []
        for root_d, dirs, _ in os.walk(out_dir):
            if os.path.basename(root_d) == job["name"] and os.path.basename(os.path.dirname(root_d)) == "predictions":
                matched_dirs.append(root_d)
        if matched_dirs:
            jdir = matched_dirs[0]
            with open(os.path.join(jdir, "chain_map.json"), "w", encoding="utf-8") as f:
                json.dump(job["chain_map"], f, indent=2)
            exporter.submit_job(job["name"], jdir)
    exported = exporter.wait_all()

    if triton_zip:
        save_zipped_cache(local_triton_cache, triton_zip, max_gb=2.0)

    if cfg["enable_ipsae"]:
        run_ipsae_batch_once(out_dir, backend="boltz2", ipsae_bin=ready["ipsae_bin"], drive_dir=drive_dir, ipsae_png=cfg["ipsae_png"])

    print(f"\\nBoltz-2 batch complete in {time.time() - t_start:.1f}s. Exported {len(exported)} archive(s).")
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
# 3. INTELLIFOLD 2.0.4 (JAX AlphaFold 3 Engine + --steering + ColabFold MSA)
# =====================================================================

def build_intellifold_cells(ref_code: str, csv_code: str, runtime_code: str) -> list[tuple[str, str]]:
    cell0 = make_header_cell(
        title="IntelliFold-2 (v2.0.4 JAX AlphaFold 3 Engine)",
        notebook_relpath="Colab_IntelliFold/IntelliFold.ipynb",
        description=(
            "Batch biomolecular structure prediction using **IntelliFold-2 (`2.0.4`)** running on the "
            "Apache-2.0 AlphaFold 3 JAX inference engine, with native directory batching, optional "
            "physical diffusion steering (`--steering`) for small-molecule poses, built-in deduplicated "
            "ColabFold MSA search (or pre-computed `Colab_MSA`), and single-pass `ipSAE_batch` analysis."
        ),
        gpu_note="L4 24 GB, A100 40–80 GB, H100 80 GB, G4 Blackwell 96 GB (T4 15 GB supported for small targets).",
        citation_block=(
            "```bibtex\n"
            "@article{qiao2026intellifold2,\n"
            "  title={IntelliFold-2: Surpassing AlphaFold 3 via Architectural Refinement and Structural Consistency},\n"
            "  author={Qiao, L. and Yan, H. and Liu, G. and Guo, G. and Sun, S.},\n"
            "  journal={bioRxiv},\n"
            "  year={2026},\n"
            "  doi={10.64898/2026.02.09.704787}\n"
            "}\n"
            "```"
        ),
    )

    cell1 = make_upload_cell("IntelliFold_Results")

    cell2 = (
        "#@title Cell 2: Install IntelliFold 2.0.4 (JAX AF3 Engine, Zero Restart)\n"
        "#@markdown Clones `IntelliGen-AI/IntelliFold`, builds the vendored Apache-2.0 AlphaFold 3 JAX engine (`build_data`, ~30 s), installs `intellifold==2.0.4` into `/opt/fold-venvs/intellifold`, and verifies JAX GPU access.\n"
        "force_reinstall = False  #@param {type:\"boolean\"}\n"
        + UV_BOOTSTRAP_SNIPPET
        + """
READY_FILE = "/content/.intellifold_ready.json"
VENV_DIR = "/opt/fold-venvs/intellifold"
VENV_PY = f"{VENV_DIR}/bin/python"
VENV_BIN = f"{VENV_DIR}/bin"
REPO_DIR = "/opt/IntelliFold"

gpu_info = get_quick_gpu_info()
print(f"GPU: {gpu_info['name']} | {gpu_info['vram_gib']} GiB | {gpu_info['sm']} | Driver {gpu_info['driver']}")
if not gpu_info["available"]:
    raise RuntimeError("No NVIDIA GPU detected. Switch Colab Runtime to GPU.")

global_settings = globals().get("global_settings", {})
global_settings["gpu_info"] = gpu_info

if os.path.isfile(READY_FILE) and os.path.isfile(VENV_PY) and not force_reinstall:
    with open(READY_FILE) as f:
        ready = json.load(f)
    print(f"IntelliFold 2.0.4 JAX environment already ready (JAX devices: {ready['jax_devices']}).")
    global_settings["env_ready"] = ready
else:
    uv_bin = ensure_uv()
    if force_reinstall and os.path.isdir(VENV_DIR):
        shutil.rmtree(VENV_DIR)
    if not os.path.isdir(VENV_DIR):
        run_checked([uv_bin, "venv", "--python", "3.12", VENV_DIR])

    if force_reinstall and os.path.isdir(REPO_DIR):
        shutil.rmtree(REPO_DIR)
    if not os.path.isdir(REPO_DIR):
        run_checked(["git", "clone", "--depth", "1", "https://github.com/IntelliGen-AI/IntelliFold.git", REPO_DIR])

    # Install vendored Apache-2.0 AF3 JAX engine + CCD build_data + intellifold 2.0.4 + ipSAE_batch
    run_checked([uv_bin, "pip", "install", "--python", VENV_PY, f"{REPO_DIR}/third_party/alphafold3"])
    run_checked([f"{VENV_BIN}/build_data"])
    run_checked([
        uv_bin, "pip", "install", "--python", VENV_PY,
        "intellifold==2.0.4", "nvidia-ml-py", "requests",
        "git+https://github.com/JKourelis/ipSAE_batch.git",
    ])

    # Resolve bundled NVIDIA CUDA libs from JAX so system CUDA never shadows them
    nvidia_ld = discover_nvidia_ld_path(VENV_PY)

    check_env = os.environ.copy()
    if nvidia_ld:
        check_env["LD_LIBRARY_PATH"] = f"{nvidia_ld}:{check_env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    jax_probe = subprocess.run(
        [VENV_PY, "-c", "import jax; devs = [str(d) for d in jax.devices()]; print(','.join(devs))"],
        capture_output=True, text=True, env=check_env, timeout=60,
    )
    jax_devices = jax_probe.stdout.strip() if jax_probe.returncode == 0 else f"probe_failed:{jax_probe.stderr[-200:]}"
    print(f"JAX devices: {jax_devices}")

    ready = {
        "tool": "intellifold",
        "version": "2.0.4",
        "venv_dir": VENV_DIR,
        "venv_python": VENV_PY,
        "intellifold_bin": f"{VENV_BIN}/intellifold",
        "ipsae_bin": f"{VENV_BIN}/ipsae-batch",
        "nvidia_ld_path": nvidia_ld,
        "jax_devices": jax_devices,
        "gpu": gpu_info,
    }
    with open(READY_FILE, "w", encoding="utf-8") as f:
        json.dump(ready, f, indent=2)
    global_settings["env_ready"] = ready
    print("IntelliFold 2.0.4 setup complete (no kernel restart required).")
"""
    )

    cell3 = make_processor_cell("IntelliFold 2.0.4", ref_code, csv_code, runtime_code)

    cell4 = """#@title Cell 4: Configure IntelliFold 2.0.4 Prediction Parameters
seeds = "42"  #@param {type:"string"}
#@markdown > Comma-separated integer model seeds (for example `42,43,44`).
use_msa_server = True  #@param {type:"boolean"}
#@markdown > Query ColabFold MMseqs2 API (deduplicated per unique sequence) when pre-computed MSAs are not supplied.
colabfold_mode = "env"  #@param ["env", "all"]
enable_steering = False  #@param {type:"boolean"}
#@markdown > Enable physical diffusion steering (`--steering`, improves PoseBusters ligand validity from ~72% to ~93%).
steering_num_gd_steps = 20  #@param {type:"integer"}
steering_weight_scale = 1.0  #@param {type:"number"}
enable_ipsae = True  #@param {type:"boolean"}
ipsae_png = False  #@param {type:"boolean"}
skip_existing = True  #@param {type:"boolean"}

parsed_seeds = [int(s.strip()) for s in seeds.split(",") if s.strip().isdigit()] or [42]
global_settings["config"] = {
    "seeds": parsed_seeds,
    "use_msa_server": bool(use_msa_server),
    "colabfold_mode": colabfold_mode,
    "enable_steering": bool(enable_steering),
    "steering_num_gd_steps": int(steering_num_gd_steps),
    "steering_weight_scale": float(steering_weight_scale),
    "enable_ipsae": bool(enable_ipsae),
    "ipsae_png": bool(ipsae_png),
    "skip_existing": bool(skip_existing),
}
print("IntelliFold 2.0.4 config:", json.dumps(global_settings["config"], indent=2))
"""

    cell5 = """#@title Cell 5: Run IntelliFold 2.0.4 JAX Batch, Export & Single-Pass ipSAE
import json
import os
import time

ready = global_settings["env_ready"]
cfg = global_settings["config"]
jobs = global_settings["jobs"]
drive_dir = global_settings.get("drive_output_dir", "")
cache_dir = global_settings.get("drive_cache_dir", "")

run_id = time.strftime("intellifold_%Y%m%d_%H%M%S")
run_dir = f"/content/runs/{run_id}"
in_dir = os.path.join(run_dir, "inputs")
out_dir = os.path.join(run_dir, "predictions")
msa_cache_dir = "/content/colabfold_msa_cache"
model_dir = "/content/intellifold_model_v2"
local_jax_cache = "/content/jax_cache_intellifold"
for d in (in_dir, out_dir, msa_cache_dir, model_dir, local_jax_cache):
    os.makedirs(d, exist_ok=True)

gpu = ready["gpu"]
jax_zip = os.path.join(cache_dir, f"intellifold_jax_{gpu['sm']}.zip") if cache_dir else ""
if jax_zip:
    restore_zipped_cache(jax_zip, local_jax_cache)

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
    t_start = time.time()
    if msa_root:
        preflight_msa_summary(active_jobs, msa_root)
    active_jobs = sort_jobs_depth_aware(active_jobs, msa_root)
    # 1. Resolve or fetch MSAs deduplicated by sequence SHA-256
    client = ColabFoldMSAClient()
    msa_text_cache: dict[str, str] = {}

    for job in active_jobs:
        msa_map, stats = find_precomputed_msas_for_job(job, msa_root) if msa_root else ({}, {"use_library": False})
        job_msa_texts: dict[str, dict[str, str]] = {}
        for ent in job["entities"]:
            if ent["type"] != "protein":
                continue
            sha = ent["seq_sha256"]
            unpaired_txt = ""
            paired_txt = ""
            if sha in msa_map and os.path.isfile(msa_map[sha]["unpaired"]):
                with open(msa_map[sha]["unpaired"], "r", encoding="utf-8", errors="replace") as f:
                    unpaired_txt = sanitize_a3m_text(f.read())
                if msa_map[sha].get("paired") and os.path.isfile(msa_map[sha]["paired"]):
                    with open(msa_map[sha]["paired"], "r", encoding="utf-8", errors="replace") as f:
                        paired_txt = sanitize_a3m_text(f.read())
            elif stats["use_library"]:
                unpaired_txt = f">query\\n{ent['sequence']}\\n"
            elif cfg["use_msa_server"]:
                cached_file = os.path.join(msa_cache_dir, f"{sha[:16]}.a3m")
                if sha in msa_text_cache:
                    unpaired_txt = msa_text_cache[sha]
                elif os.path.isfile(cached_file):
                    with open(cached_file, "r", encoding="utf-8", errors="replace") as f:
                        unpaired_txt = sanitize_a3m_text(f.read())
                    msa_text_cache[sha] = unpaired_txt
                else:
                    print(f"Fetching ColabFold MSA for {ent['user_name']} ({len(ent['sequence'])} aa)...")
                    unpaired_txt, _ = client.search(ent["sequence"], mode=cfg["colabfold_mode"])
                    with open(cached_file, "w", encoding="utf-8") as f:
                        f.write(unpaired_txt)
                    msa_text_cache[sha] = unpaired_txt
            else:
                unpaired_txt = f">query\\n{ent['sequence']}\\n"
            job_msa_texts[sha] = {"unpaired_text": unpaired_txt, "paired_text": paired_txt}

        af3_doc = to_intellifold_af3_json(job, msa_text_map=job_msa_texts, model_seeds=cfg["seeds"])
        with open(os.path.join(in_dir, f"{job['name']}.json"), "w", encoding="utf-8") as f:
            json.dump(af3_doc, f, indent=2)

    # 2. Single directory-level JAX invocation (resumable, single model load)
    env = os.environ.copy()
    if ready.get("nvidia_ld_path"):
        env["LD_LIBRARY_PATH"] = f"{ready['nvidia_ld_path']}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env["JAX_COMPILATION_CACHE_DIR"] = local_jax_cache

    cmd = [
        ready["intellifold_bin"], "predict", in_dir,
        "--model-dir", model_dir,
        "--output-dir", out_dir,
        "--",
        "--norun_data_pipeline",
    ]
    if cfg["enable_steering"]:
        cmd.extend([
            "--steering",
            "--steering_num_gd_steps", str(cfg["steering_num_gd_steps"]),
            "--steering_weight_scale", str(cfg["steering_weight_scale"]),
        ])

    print(f"\\nLaunching IntelliFold 2.0.4 JAX batch ({len(active_jobs)} job(s), steering={cfg['enable_steering']})...")
    rc, tail = run_process_with_timeout(cmd, env=env, timeout_sec=7200)
    if rc != 0:
        print(f"[ERROR] IntelliFold exited with code {rc}. Tail:")
        for l in tail[-20:]:
            print("  ", l)

    exporter = BackgroundExporter(drive_dir=drive_dir, zip_dir=os.path.join(run_dir, "zips"))
    for job in active_jobs:
        # AF3 JAX engine lowercases output directory names
        for cand in (job["name"], job["name"].lower()):
            jdir = os.path.join(out_dir, cand)
            if os.path.isdir(jdir):
                with open(os.path.join(jdir, "chain_map.json"), "w", encoding="utf-8") as f:
                    json.dump(job["chain_map"], f, indent=2)
                exporter.submit_job(job["name"], jdir)
                break
    exported = exporter.wait_all()

    if jax_zip:
        save_zipped_cache(local_jax_cache, jax_zip, max_gb=2.0)

    if cfg["enable_ipsae"]:
        run_ipsae_batch_once(out_dir, backend="alphafold3", ipsae_bin=ready["ipsae_bin"], drive_dir=drive_dir, ipsae_png=cfg["ipsae_png"])

    print(f"\\nIntelliFold 2.0.4 batch complete in {time.time() - t_start:.1f}s. Exported {len(exported)} archive(s).")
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
# 4. CHAI-1 (0.6.1 Persistent Worker + Fixed SMILES + Auto low_memory + Uplifting)
# =====================================================================

def build_chai1_cells(ref_code: str, csv_code: str, runtime_code: str) -> list[tuple[str, str]]:
    cell0 = make_header_cell(
        title="Chai-1: Multi-Modal Biomolecular Structure Prediction",
        notebook_relpath="Colab_Chai1/Chai1.ipynb",
        description=(
            "Batch structure prediction using Chai-1 (`0.6.1`) running inside a persistent single-load "
            "Python worker (loads ESM-2 and Chai-1 weights once per batch), with RDKit-validated ligand SMILES, "
            "automatic `low_memory` scaling, optional `uplifting-biomolecular-modeling` acceleration, "
            "PAE export, and single-pass `ipSAE_batch` interface analysis."
        ),
        gpu_note="Requires native `bf16` (`compute_cap >= 8.0`): L4 24 GB, A100 40–80 GB, H100 80 GB, or G4 Blackwell 96 GB. T4 and V100 are not supported.",
        citation_block=(
            "```bibtex\n"
            "@article{chai2024chai1,\n"
            "  title={Chai-1: Decoding the molecular interactions of life},\n"
            "  author={{Chai Discovery Team}},\n"
            "  journal={bioRxiv},\n"
            "  year={2024},\n"
            "  doi={10.1101/2024.10.10.615955}\n"
            "}\n"
            "```"
        ),
    )

    cell1 = make_upload_cell("Chai1_Results")

    cell2 = (
        "#@title Cell 2: Install Chai-1 (Persistent Worker, Zero Restart)\n"
        "#@markdown Aborts immediately on unsupported GPUs (`compute_cap < 8.0`), installs `chai_lab==0.6.1` into `/opt/fold-venvs/chai1` (`torch 2.7.1+cu128`, `rdkit==2023.9.5`, `pandas<2.3`, `numpy==1.26.4`), and applies the PAE export patch.\n"
        "install_uplifting = True  #@param {type:\"boolean\"}\n"
        "force_reinstall = False  #@param {type:\"boolean\"}\n"
        + UV_BOOTSTRAP_SNIPPET
        + """
READY_FILE = "/content/.chai1_ready.json"
VENV_DIR = "/opt/fold-venvs/chai1"
VENV_PY = f"{VENV_DIR}/bin/python"
UPLIFT_DIR = "/opt/uplifting"

gpu_info = get_quick_gpu_info()
print(f"GPU: {gpu_info['name']} | {gpu_info['vram_gib']} GiB | {gpu_info['sm']} | Driver {gpu_info['driver']}")
if not gpu_info["available"]:
    raise RuntimeError("No NVIDIA GPU detected. Switch Colab Runtime to GPU.")
if gpu_info["compute_cap"] < 8.0:
    raise RuntimeError(f"Chai-1 requires bfloat16 (compute capability >= 8.0: L4, A100, H100, or G4). Detected {gpu_info['name']} ({gpu_info['sm']}).")

global_settings = globals().get("global_settings", {})
global_settings["gpu_info"] = gpu_info

if os.path.isfile(READY_FILE) and os.path.isfile(VENV_PY) and not force_reinstall:
    with open(READY_FILE) as f:
        ready = json.load(f)
    print(f"Chai-1 environment already ready (pae_patched={ready['pae_patched']}, uplifting={ready['uplifting_installed']}).")
    global_settings["env_ready"] = ready
else:
    uv_bin = ensure_uv()
    if force_reinstall and os.path.isdir(VENV_DIR):
        shutil.rmtree(VENV_DIR)
    if not os.path.isdir(VENV_DIR):
        run_checked([uv_bin, "venv", "--python", "3.12", VENV_DIR])

    # torch 2.7.1+cu128 via --index-url supports L4/A100/H100 and Blackwell sm_120 (chai-lab#381)
    run_checked([
        uv_bin, "pip", "install", "--python", VENV_PY,
        "torch==2.7.1", "--index-url", "https://download.pytorch.org/whl/cu128",
    ])
    # Pin rdkit==2023.9.5 (EmbedParameters.useChirality) and pandas<2.3 (aligned_pqt groupby compatibility)
    run_checked([
        uv_bin, "pip", "install", "--python", VENV_PY,
        "numpy==1.26.4", "rdkit==2023.9.5", "pandas>=2.1,<2.3", "pyarrow",
        "typer>=0.12", "gemmi>=0.6.3,<0.7", "biopython>=1.83", "antipickle==0.2.0",
        "tmtools>=0.0.3", "modelcif>=1.0", "pandera>=0.24", "numba>=0.59",
        "einops>=0.8", "jaxtyping>=0.2.25", "beartype>=0.18", "matplotlib",
        "tqdm>=4.66", "requests", "nvidia-ml-py", "scipy",
        "git+https://github.com/JKourelis/ipSAE_batch.git",
    ])
    run_checked([uv_bin, "pip", "install", "--python", VENV_PY, "--no-deps", "chai_lab==0.6.1"])

    # Patch chai_lab to save pae.model_idx_{idx}.npz alongside scores BEFORE writing READY_FILE
    pae_patch = r'''
import inspect, chai_lab.chai1 as c1

path = inspect.getsourcefile(c1)
txt = open(path, "r", encoding="utf-8").read()
marker = "pae.model_idx_"
if marker not in txt:
    target = 'np.savez(output_dir.joinpath(f"scores.model_idx_{idx}.npz"), **scores_to_save)'
    replacement = (
        target
        + '\n        try:\n'
        + '            np.savez_compressed(output_dir.joinpath(f"pae.model_idx_{idx}.npz"), pae=pae_scores[idx].detach().cpu().numpy())\n'
        + '        except Exception:\n'
        + '            pass'
    )
    if target in txt:
        txt = txt.replace(target, replacement, 1)
        with open(path, "w", encoding="utf-8") as f:
            f.write(txt)
        print("Patched Chai-1 PAE export in:", path)
    else:
        print("Note: Chai-1 scores save anchor not matched; continuing without PAE patch.")
else:
    print("Chai-1 PAE export patch already present.")
'''
    pr = subprocess.run([VENV_PY, "-c", pae_patch], capture_output=True, text=True)
    print(pr.stdout.strip())
    pae_patched = pr.returncode == 0

    uplifting_ok = False
    if install_uplifting and gpu_info["compute_cap"] in (8.0, 9.0, 10.0, 12.0):
        try:
            if not os.path.isdir(UPLIFT_DIR):
                run_checked([
                    "git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                    "https://github.com/anthropics/uplifting-biomolecular-modeling.git",
                    UPLIFT_DIR,
                ])
                run_checked(["git", "-C", UPLIFT_DIR, "sparse-checkout", "set", "common", "chai1"])
            else:
                run_checked(["git", "-C", UPLIFT_DIR, "sparse-checkout", "add", "common", "chai1"])
            run_checked([uv_bin, "pip", "install", "--python", VENV_PY, "--no-deps", "-e", f"{UPLIFT_DIR}/common/opt_core"])
            run_checked([uv_bin, "pip", "install", "--python", VENV_PY, "--no-deps", "-e", f"{UPLIFT_DIR}/chai1/opt"])
            uplifting_ok = True
            print("Installed uplifting-biomolecular-modeling (chai1 + opt_core).")
        except Exception as exc:
            print(f"[Uplifting warning] Could not install uplifting kit ({exc}); stock persistent Chai-1 remains active.")

    nvidia_ld = discover_nvidia_ld_path(VENV_PY)

    ready = {
        "tool": "chai1",
        "version": "0.6.1",
        "venv_dir": VENV_DIR,
        "venv_python": VENV_PY,
        "ipsae_bin": f"{VENV_DIR}/bin/ipsae-batch",
        "nvidia_ld_path": nvidia_ld,
        "pae_patched": pae_patched,
        "uplifting_installed": uplifting_ok,
        "gpu": gpu_info,
    }
    with open(READY_FILE, "w", encoding="utf-8") as f:
        json.dump(ready, f, indent=2)
    global_settings["env_ready"] = ready
    print("Chai-1 setup complete (no kernel restart required).")
"""
    )

    cell3 = make_processor_cell("Chai-1", ref_code, csv_code, runtime_code)

    cell4 = """#@title Cell 4: Configure Chai-1 Prediction Parameters
optimization_mode = "auto"  #@param ["auto", "off", "exact", "fast", "big"]
num_trunk_recycles = 3  #@param {type:"integer"}
num_diffn_timesteps = 200  #@param {type:"integer"}
seed = 42  #@param {type:"integer"}
use_esm_embeddings = True  #@param {type:"boolean"}
use_msa_server = True  #@param {type:"boolean"}
low_memory_mode = "auto"  #@param ["auto", "true", "false"]
#@markdown > `auto` disables CPU offloading when GPU VRAM >= 75 GiB (10–20% faster on A100 80 GB, H100, and G4).
enable_ipsae = True  #@param {type:"boolean"}
ipsae_png = False  #@param {type:"boolean"}
skip_existing = True  #@param {type:"boolean"}

gpu_vram = global_settings.get("gpu_info", {}).get("vram_gib", 24.0)
resolved_low_mem = (gpu_vram < 75.0) if low_memory_mode == "auto" else (low_memory_mode == "true")

global_settings["config"] = {
    "optimization_mode": optimization_mode,
    "num_trunk_recycles": int(num_trunk_recycles),
    "num_diffn_timesteps": int(num_diffn_timesteps),
    "seed": int(seed),
    "use_esm_embeddings": bool(use_esm_embeddings),
    "use_msa_server": bool(use_msa_server),
    "low_memory": bool(resolved_low_mem),
    "enable_ipsae": bool(enable_ipsae),
    "ipsae_png": bool(ipsae_png),
    "skip_existing": bool(skip_existing),
}
print(f"Chai-1 config (low_memory={resolved_low_mem} on {gpu_vram} GiB GPU):", json.dumps(global_settings["config"], indent=2))
"""

    cell5 = """#@title Cell 5: Run Persistent Chai-1 Worker, Export & Single-Pass ipSAE
import json
import os
import time

ready = global_settings["env_ready"]
cfg = global_settings["config"]
jobs = global_settings["jobs"]
drive_dir = global_settings.get("drive_output_dir", "")
cache_dir = global_settings.get("drive_cache_dir", "")

run_id = time.strftime("chai1_%Y%m%d_%H%M%S")
run_dir = f"/content/runs/{run_id}"
in_dir = os.path.join(run_dir, "inputs")
out_dir = os.path.join(run_dir, "predictions")
pqt_dir = os.path.join(run_dir, "msa_pqt")
for d in (in_dir, out_dir, pqt_dir):
    os.makedirs(d, exist_ok=True)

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
    t_start = time.time()
    if msa_root:
        preflight_msa_summary(active_jobs, msa_root)
    active_jobs = sort_jobs_depth_aware(active_jobs, msa_root)
    job_specs = []
    for job in active_jobs:
        fasta_str, warns = to_chai1_fasta(job)
        for w in warns:
            print(f"  [WARN] {job['name']}: {w}")
        fasta_path = os.path.join(in_dir, f"{job['name']}.fasta")
        with open(fasta_path, "w", encoding="utf-8") as f:
            f.write(fasta_str)
        msa_map, stats = find_precomputed_msas_for_job(job, msa_root) if msa_root else ({}, {"use_library": False})
        job_specs.append({
            "name": job["name"],
            "fasta": fasta_path,
            "out_dir": os.path.join(out_dir, job["name"]),
            "chain_map": job["chain_map"],
            "precomp_msas": {sha: info["unpaired"] for sha, info in msa_map.items()} if stats["use_library"] else {},
        })

    spec_file = os.path.join(run_dir, "chai1_batch.json")
    with open(spec_file, "w", encoding="utf-8") as f:
        json.dump({"config": cfg, "jobs": job_specs, "pqt_dir": pqt_dir}, f, indent=2)

    # Persistent Python worker: imports Chai-1 once, converts A3M->PQT cleanly, loops over all jobs with zero 90s sleeps
    worker_script = os.path.join(run_dir, "chai1_worker.py")
    with open(worker_script, "w", encoding="utf-8") as f:
        f.write('''import gc, hashlib, json, os, re, sys, time
from pathlib import Path
import pandas as pd
import torch
from chai_lab.chai1 import run_inference

def a3m_to_pqt(a3m_path: str, pqt_dir: str) -> Path:
    raw = open(a3m_path, "r", encoding="utf-8", errors="replace").read().replace("\\x00", "")
    seqs = []
    cur_h, cur_s = None, []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur_h is not None and cur_s:
                seqs.append((cur_h, "".join(cur_s)))
            cur_h, cur_s = line, []
        else:
            cur_s.append(line)
    if cur_h is not None and cur_s:
        seqs.append((cur_h, "".join(cur_s)))
    query_seq = re.sub(r"[a-z-]", "", seqs[0][1]).upper()
    sha = hashlib.sha256(query_seq.encode("utf-8")).hexdigest()
    out_pqt = Path(pqt_dir) / f"{sha}.aligned.pqt"
    rows = []
    for idx, (h, s) in enumerate(seqs):
        m = re.search(r"OX=(\\\\d+)", h)
        pair_key = m.group(1) if m else ("" if idx > 0 else "query")
        rows.append({
            "sequence": s,
            "source_database": "query" if idx == 0 else "uniref90",
            "pairing_key": pair_key,
            "comment": h.lstrip(">"),
        })
    pd.DataFrame(rows).to_parquet(out_pqt, index=False)
    return out_pqt

with open(sys.argv[1]) as f:
    payload = json.load(f)
cfg = payload["config"]
pqt_dir = payload["pqt_dir"]

for idx, job in enumerate(payload["jobs"], start=1):
    t0 = time.time()
    out_p = Path(job["out_dir"])
    out_p.mkdir(parents=True, exist_ok=True)
    msa_dir = None
    use_srv = cfg["use_msa_server"]
    if job["precomp_msas"]:
        job_pqt = Path(pqt_dir) / job["name"]
        job_pqt.mkdir(parents=True, exist_ok=True)
        for a3m_p in job["precomp_msas"].values():
            a3m_to_pqt(a3m_p, str(job_pqt))
        msa_dir = job_pqt
        use_srv = False

    print(f"[{idx}/{len(payload['jobs'])}] Folding {job['name']} (msa_server={use_srv}, low_memory={cfg['low_memory']})...", flush=True)
    try:
        run_inference(
            fasta_file=Path(job["fasta"]),
            output_dir=out_p,
            num_trunk_recycles=cfg["num_trunk_recycles"],
            num_diffn_timesteps=cfg["num_diffn_timesteps"],
            seed=cfg["seed"],
            use_esm_embeddings=cfg["use_esm_embeddings"],
            use_msa_server=use_srv,
            msa_directory=msa_dir,
            low_memory=cfg["low_memory"],
        )
        with open(out_p / "chain_map.json", "w", encoding="utf-8") as cf:
            json.dump(job["chain_map"], cf, indent=2)
        print(f"   Done in {time.time() - t0:.1f}s.", flush=True)
    except Exception as exc:
        print(f"   [ERROR] {job['name']} failed: {exc}", flush=True)
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
''')

    env = os.environ.copy()
    env["PATH"] = f"{ready['venv_dir']}/bin:{env.get('PATH', '')}".rstrip(":")
    if ready.get("nvidia_ld_path"):
        env["LD_LIBRARY_PATH"] = f"{ready['nvidia_ld_path']}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")

    opt_mode = cfg["optimization_mode"]
    gpu = ready["gpu"]
    if opt_mode == "auto":
        opt_mode = "fast" if (ready.get("uplifting_installed") and gpu["compute_cap"] in (8.0, 9.0, 10.0)) else "off"
    if opt_mode != "off" and not ready.get("uplifting_installed"):
        opt_mode = "off"

    uplift_used = False
    if opt_mode != "off" and shutil.which("chai1-opt", path=f"{ready['venv_dir']}/bin"):
        print(f"Launching uplifting Chai-1 batch (mode={opt_mode}) for {len(active_jobs)} job(s)...")
        all_ok = True
        for spec in job_specs:
            os.makedirs(spec["out_dir"], exist_ok=True)
            cmd = [
                f"{ready['venv_dir']}/bin/chai1-opt", "pred",
                "--mode", opt_mode,
                "--num-trunk-recycles", str(cfg["num_trunk_recycles"]),
                "--num-diffn-timesteps", str(cfg["num_diffn_timesteps"]),
                "--seed", str(cfg["seed"]),
                spec["fasta"],
                spec["out_dir"],
            ]
            if cfg["use_msa_server"] and not spec["precomp_msas"]:
                cmd.insert(4, "--use-msa-server")
            rc, _ = run_process_with_timeout(cmd, env=env, timeout_sec=3600)
            if rc == 3:
                print("[Uplifting fallback] Kit declined activation (exit 3); switching to stock persistent Chai-1 worker.")
                all_ok = False
                break
            elif rc != 0:
                all_ok = False
                break
            with open(os.path.join(spec["out_dir"], "chain_map.json"), "w", encoding="utf-8") as cmf:
                json.dump(spec["chain_map"], cmf, indent=2)
        uplift_used = all_ok

    if not uplift_used:
        print(f"Launching persistent Chai-1 worker for {len(active_jobs)} job(s)...")
        rc, tail = run_process_with_timeout([ready["venv_python"], worker_script, spec_file], env=env, timeout_sec=7200)
        if rc != 0:
            print(f"[ERROR] Chai-1 worker exited with code {rc}. Tail:")
            for l in tail[-20:]:
                print("  ", l)

    exporter = BackgroundExporter(drive_dir=drive_dir, zip_dir=os.path.join(run_dir, "zips"))
    for job in active_jobs:
        jdir = os.path.join(out_dir, job["name"])
        if os.path.isdir(jdir) and any(fn.endswith(".cif") for fn in os.listdir(jdir)):
            exporter.submit_job(job["name"], jdir)
    exported = exporter.wait_all()

    if cfg["enable_ipsae"]:
        run_ipsae_batch_once(out_dir, backend="chai1", ipsae_bin=ready["ipsae_bin"], drive_dir=drive_dir, ipsae_png=cfg["ipsae_png"])

    print(f"\\nChai-1 batch complete in {time.time() - t_start:.1f}s. Exported {len(exported)} archive(s).")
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
# 5. OPENFOLD3 (0.5.1 Stock + Multi-Query JSON + Direct Weights + All Seeds/PDB)
# =====================================================================

def build_openfold3_cells(ref_code: str, csv_code: str, runtime_code: str) -> list[tuple[str, str]]:
    cell0 = make_header_cell(
        title="OpenFold3 (v0.5.1): Open-Source Biomolecular Structure Prediction",
        notebook_relpath="Colab_OpenFold3/OpenFold3.ipynb",
        description=(
            "Batch biomolecular structure prediction using **OpenFold3 (`0.5.1`)** with native multi-query "
            "JSON batching (single model load, shared MSA cache), live cuEquivariance kernel probing, "
            "empty-MSA `void` dtype guard, full multi-seed and CIF/PDB export, and single-pass `ipSAE_batch` analysis."
        ),
        gpu_note="Requires >= 32 GB VRAM: A100 40 GB / 80 GB, H100 80 GB, or G4 Blackwell 96 GB. T4 and L4 are insufficient.",
        citation_block=(
            "```bibtex\n"
            "@misc{openfold3_2025,\n"
            "  title={OpenFold3: Open-Source Biomolecular Structure Prediction},\n"
            "  author={{The OpenFold3 Team}},\n"
            "  year={2025},\n"
            "  doi={10.5281/zenodo.17485510}\n"
            "}\n"
            "```"
        ),
    )

    cell1 = make_upload_cell("OpenFold3_Results")

    cell2 = (
        "#@title Cell 2: Install OpenFold3 0.5.1 & Verify cuEquivariance Kernels (Zero Restart)\n"
        "#@markdown Installs `openfold3[cuequivariance]==0.5.1` into `/opt/fold-venvs/openfold3` using `uv` (no unused DeepSpeed/CUTLASS bloat, no `boto3` crash) and applies the empty-MSA dtype fix.\n"
        "force_reinstall = False  #@param {type:\"boolean\"}\n"
        + UV_BOOTSTRAP_SNIPPET
        + """
READY_FILE = "/content/.openfold3_ready.json"
VENV_DIR = "/opt/fold-venvs/openfold3"
VENV_PY = f"{VENV_DIR}/bin/python"
VENV_OF3 = f"{VENV_DIR}/bin/run_openfold"

gpu_info = get_quick_gpu_info()
print(f"GPU: {gpu_info['name']} | {gpu_info['vram_gib']} GiB | {gpu_info['sm']} | Driver {gpu_info['driver']}")
if not gpu_info["available"]:
    raise RuntimeError("No NVIDIA GPU detected. Switch Colab Runtime to GPU.")
if gpu_info["vram_gib"] < 30.0:
    raise RuntimeError(f"OpenFold3 requires >= 32 GB VRAM (A100/H100/G4). Detected {gpu_info['name']} ({gpu_info['vram_gib']} GiB).")

global_settings = globals().get("global_settings", {})
global_settings["gpu_info"] = gpu_info

if os.path.isfile(READY_FILE) and os.path.isfile(VENV_PY) and not force_reinstall:
    with open(READY_FILE) as f:
        ready = json.load(f)
    print(f"OpenFold3 0.5.1 environment already ready (triatt={ready['kernels']['triatt']}, trimul={ready['kernels']['trimul']}).")
    global_settings["env_ready"] = ready
else:
    uv_bin = ensure_uv()
    if force_reinstall and os.path.isdir(VENV_DIR):
        shutil.rmtree(VENV_DIR)
    if not os.path.isdir(VENV_DIR):
        run_checked([uv_bin, "venv", "--python", "3.12", VENV_DIR])

    # Headless X libs needed by rdkit/pdbeccdutils and hmmer for alignment utilities
    run_checked(["apt-get", "update", "-qq"])
    run_checked(["apt-get", "install", "-y", "-qq", "hmmer", "libxrender1", "libxext6"])

    # Install PyTorch cu128 + openfold3[cuequivariance]==0.5.1 + ipSAE_batch
    run_checked([
        uv_bin, "pip", "install", "--python", VENV_PY,
        "torch==2.10.0", "--index-url", "https://download.pytorch.org/whl/cu128",
    ])
    run_checked([
        uv_bin, "pip", "install", "--python", VENV_PY,
        "numpy==2.0.2", "pandas==2.2.3",
        "openfold3[cuequivariance]==0.5.1", "nvidia-ml-py", "requests",
        "git+https://github.com/JKourelis/ipSAE_batch.git",
    ])

    # Empty-MSA void dtype guard (replaces untyped np.array([]) in MSA modules)
    patch_script = r'''
import glob, os, openfold3

root = os.path.dirname(openfold3.__file__)
patched = 0
for p in glob.glob(os.path.join(root, "**", "*msa*.py"), recursive=True):
    txt = open(p, "r", encoding="utf-8").read()
    if "np.array([])" in txt:
        txt2 = txt.replace("np.array([])", "np.array([], dtype=np.int64)")
        with open(p, "w", encoding="utf-8") as f:
            f.write(txt2)
        patched += 1
print(f"Applied empty-MSA dtype guard to {patched} file(s).")
'''
    run_checked([VENV_PY, "-c", patch_script])

    # Real 2-second CUDA smoke test for cuEquivariance kernels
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
    nvidia_ld = discover_nvidia_ld_path(VENV_PY)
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
        "tool": "openfold3",
        "version": "0.5.1",
        "venv_dir": VENV_DIR,
        "venv_python": VENV_PY,
        "of3_bin": VENV_OF3,
        "ipsae_bin": f"{VENV_DIR}/bin/ipsae-batch",
        "nvidia_ld_path": nvidia_ld,
        "kernels": kernels,
        "gpu": gpu_info,
    }
    with open(READY_FILE, "w", encoding="utf-8") as f:
        json.dump(ready, f, indent=2)
    global_settings["env_ready"] = ready
    print("OpenFold3 0.5.1 setup complete (no kernel restart required).")
"""
    )

    cell3 = make_processor_cell("OpenFold3 0.5.1", ref_code, csv_code, runtime_code)

    cell4 = """#@title Cell 4: Configure OpenFold3 0.5.1 Prediction Parameters
num_recycles = 10  #@param {type:"integer"}
num_model_seeds = 1  #@param {type:"integer"}
num_diffusion_samples = 1  #@param {type:"integer"}
seeds = "42"  #@param {type:"string"}
precision = "bf16-mixed"  #@param ["bf16-mixed", "32-true"]
structure_format = "cif"  #@param ["cif", "pdb"]
use_msa_server = True  #@param {type:"boolean"}
use_templates = False  #@param {type:"boolean"}
enable_ipsae = True  #@param {type:"boolean"}
ipsae_png = False  #@param {type:"boolean"}
skip_existing = True  #@param {type:"boolean"}

parsed_seeds = [int(s.strip()) for s in seeds.split(",") if s.strip().isdigit()] or [42]
if len(parsed_seeds) < int(num_model_seeds):
    base = parsed_seeds[-1]
    while len(parsed_seeds) < int(num_model_seeds):
        base += 1
        parsed_seeds.append(base)

global_settings["config"] = {
    "num_recycles": int(num_recycles),
    "num_model_seeds": int(num_model_seeds),
    "num_diffusion_samples": int(num_diffusion_samples),
    "seeds": parsed_seeds[: max(1, int(num_model_seeds))],
    "precision": precision,
    "structure_format": structure_format,
    "use_msa_server": bool(use_msa_server),
    "use_templates": bool(use_templates),
    "enable_ipsae": bool(enable_ipsae),
    "ipsae_png": bool(ipsae_png),
    "skip_existing": bool(skip_existing),
}
print("OpenFold3 config:", json.dumps(global_settings["config"], indent=2))
"""

    cell5 = """#@title Cell 5: Run Persistent OpenFold3 Multi-Query Batch, Export & Single-Pass ipSAE
import json
import os
import time
import yaml

ready = global_settings["env_ready"]
cfg = global_settings["config"]
jobs = global_settings["jobs"]
drive_dir = global_settings.get("drive_output_dir", "")
cache_dir = global_settings.get("drive_cache_dir", "")

run_id = time.strftime("openfold3_%Y%m%d_%H%M%S")
run_dir = f"/content/runs/{run_id}"
out_dir = os.path.join(run_dir, "predictions")
sanitized_msa_dir = os.path.join(run_dir, "sanitized_msas")
os.makedirs(out_dir, exist_ok=True)
os.makedirs(sanitized_msa_dir, exist_ok=True)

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
    t_start = time.time()
    if msa_root:
        preflight_msa_summary(active_jobs, msa_root)
    active_jobs = sort_jobs_depth_aware(active_jobs, msa_root)
    precomp_queries = {}
    online_queries = {}

    for job in active_jobs:
        msa_map, stats = find_precomputed_msas_for_job(job, msa_root) if msa_root else ({}, {"use_library": False})
        sanitized_map = {}
        if stats["use_library"]:
            for ent in job["entities"]:
                if ent["type"] != "protein":
                    continue
                sha = ent["seq_sha256"]
                if sha in sanitized_map:
                    continue
                u_dst = os.path.join(sanitized_msa_dir, f"{job['name']}_{sha[:12]}_main.a3m")
                p_dst = os.path.join(sanitized_msa_dir, f"{job['name']}_{sha[:12]}_paired.a3m")
                stub_txt = f">{ent['user_name']}\\n{ent['sequence']}\\n"
                if sha in msa_map:
                    info = msa_map[sha]
                    with open(info["unpaired"], "r", encoding="utf-8", errors="replace") as f:
                        u_clean = sanitize_a3m_text(f.read())
                    with open(u_dst, "w", encoding="utf-8") as f:
                        f.write(u_clean)
                    if info.get("paired") and os.path.isfile(info["paired"]):
                        with open(info["paired"], "r", encoding="utf-8", errors="replace") as f:
                            p_clean = sanitize_a3m_text(f.read())
                    else:
                        p_clean = stub_txt
                    with open(p_dst, "w", encoding="utf-8") as f:
                        f.write(p_clean)
                else:
                    with open(u_dst, "w", encoding="utf-8") as f:
                        f.write(stub_txt)
                    with open(p_dst, "w", encoding="utf-8") as f:
                        f.write(stub_txt)
                sanitized_map[sha] = {"unpaired": u_dst, "paired": p_dst}
            precomp_queries[job["name"]] = to_openfold3_query(job, msa_map=sanitized_map, use_msas=True)
        else:
            online_queries[job["name"]] = to_openfold3_query(job, msa_map=None, use_msas=cfg["use_msa_server"])

    use_cueq = bool(ready["kernels"].get("triatt") and ready["kernels"].get("trimul"))
    runner_cfg = {
        "experiment_settings": {
            "mode": "predict",
            "output_dir": out_dir,
            "use_msa_server": cfg["use_msa_server"],
            "use_templates": cfg["use_templates"],
        },
        "pl_trainer_args": {
            "precision": cfg["precision"],
            "devices": 1,
        },
        "model_update": {
            "presets": ["predict"],
            "custom": {
                "settings": {
                    "memory": {
                        "eval": {
                            "use_deepspeed_evo_attention": False,
                            "use_cueq_triangle_kernels": use_cueq,
                        }
                    }
                },
                "architecture": {
                    "shared": {"num_recycles": cfg["num_recycles"]}
                },
            },
        },
        "output_writer_settings": {
            "structure_format": cfg["structure_format"],
        },
        "msa_computation_settings": {
            "cleanup_msa_dir": False,
        },
    }

    env = os.environ.copy()
    env["PATH"] = f"{ready['venv_dir']}/bin:{env.get('PATH', '')}".rstrip(":")
    if ready.get("nvidia_ld_path"):
        env["LD_LIBRARY_PATH"] = f"{ready['nvidia_ld_path']}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    env["CUEQ_TRIMUL_FALLBACK_THRESHOLD"] = "0"
    env["CUEQ_TRIATTN_FALLBACK_THRESHOLD"] = "0"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"

    def _run_query_set(label: str, queries: dict, use_srv: bool) -> int:
        q_path = os.path.join(run_dir, f"queries_{label}.json")
        with open(q_path, "w", encoding="utf-8") as f:
            json.dump({"seeds": cfg["seeds"], "queries": queries}, f, indent=2)
        r_cfg = dict(runner_cfg)
        r_cfg["experiment_settings"] = dict(runner_cfg["experiment_settings"], use_msa_server=use_srv)
        r_path = os.path.join(run_dir, f"runner_{label}.yml")
        with open(r_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(r_cfg, f, sort_keys=False)

        cmd = [
            ready["of3_bin"], "predict",
            "--query_json", q_path,
            "--output_dir", out_dir,
            "--runner_yaml", r_path,
            "--num_diffusion_samples", str(cfg["num_diffusion_samples"]),
            "--num_model_seeds", str(cfg["num_model_seeds"]),
            "--use_msa_server", str(use_srv),
            "--use_templates", str(cfg["use_templates"]),
        ]
        print(f"\\nLaunching persistent OpenFold3 batch '{label}' ({len(queries)} query/queries, cueq={use_cueq}, msa_server={use_srv})...")
        rc, tail = run_process_with_timeout(cmd, env=env, timeout_sec=7200)
        if rc != 0:
            print(f"[ERROR] OpenFold3 batch '{label}' failed (rc={rc}). Tail:")
            for l in tail[-20:]:
                print("  ", l)
        return rc

    if precomp_queries:
        _run_query_set("precomp", precomp_queries, use_srv=False)
    if online_queries:
        _run_query_set("online", online_queries, use_srv=cfg["use_msa_server"])

    # Export ALL seeds and both .cif / .pdb files per job (fixes multi-seed & PDB silent drop)
    exporter = BackgroundExporter(drive_dir=drive_dir, zip_dir=os.path.join(run_dir, "zips"))
    for job in active_jobs:
        jdir = os.path.join(out_dir, job["name"])
        if os.path.isdir(jdir):
            has_struct = any(
                fn.endswith((".cif", ".mmcif", ".pdb"))
                for _, _, files in os.walk(jdir) for fn in files
            )
            if has_struct:
                with open(os.path.join(jdir, "chain_map.json"), "w", encoding="utf-8") as f:
                    json.dump(job["chain_map"], f, indent=2)
                exporter.submit_job(job["name"], jdir)
    exported = exporter.wait_all()

    if cfg["enable_ipsae"] and cfg["structure_format"] == "cif":
        run_ipsae_batch_once(out_dir, backend="openfold3", ipsae_bin=ready["ipsae_bin"], drive_dir=drive_dir, ipsae_png=cfg["ipsae_png"])
    elif cfg["enable_ipsae"]:
        print("Note: ipSAE_batch OpenFold3 reader requires structure_format='cif'; skipping ipSAE for PDB outputs.")

    print(f"\\nOpenFold3 0.5.1 batch complete in {time.time() - t_start:.1f}s. Exported {len(exported)} archive(s).")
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
# 6. ESMFOLD2 (Biohub esm 3.5.0, ESMFold2-Fast & ESMFold2, Triton fused)
# =====================================================================

def build_esmfold2_cells(ref_code: str, csv_code: str, runtime_code: str) -> list[tuple[str, str]]:
    cell0 = make_header_cell(
        title="ESMFold2: All-Atom Structure Prediction (Biohub ESMC-6B)",
        notebook_relpath="Colab_ESMFold2/ESMFold2.ipynb",
        description=(
            "Batch all-atom biomolecular structure prediction using Biohub's **ESMFold2** (`biohub/ESMFold2` "
            "48-layer trunk with optional MSA, and `biohub/ESMFold2-Fast` 24-layer single-sequence trunk) built "
            "on `ESMC-6B`. Uses `esm==3.5.0` with its built-in Triton `fused` kernel backend (zero C++ builds, "
            "zero kernel restart), loads weights once per batch, and exports AlphaFold 3-compatible confidence "
            "JSONs for single-pass `ipSAE_batch` interface analysis."
        ),
        gpu_note="Requires >= 20 GB VRAM (`ESMC-6B` weights ~12 GB in `bf16`): L4 24 GB, A100 40–80 GB, H100 80 GB, or G4 Blackwell 96 GB. T4 15 GB is not supported.",
        citation_block=(
            "```bibtex\n"
            "@article{biohub2026esmfold2,\n"
            "  title={A world model of protein biology: ESMC, ESMFold2, and ESM Atlas},\n"
            "  author={{Biohub / EvolutionaryScale}},\n"
            "  journal={bioRxiv},\n"
            "  year={2026},\n"
            "  doi={10.64898/2026.06.03.729735}\n"
            "}\n"
            "```"
        ),
    )

    cell1 = make_upload_cell("ESMFold2_Results")

    cell2 = (
        "#@title Cell 2: Install Biohub ESMFold2 (`esm==3.5.0`, Zero Restart)\n"
        "#@markdown Checks GPU VRAM (`>= 20 GiB`) and installs `esm==3.5.0` (with built-in Triton `fused` kernels) plus `ipSAE_batch` into `/opt/fold-venvs/esmfold2`.\n"
        "force_reinstall = False  #@param {type:\"boolean\"}\n"
        + UV_BOOTSTRAP_SNIPPET
        + """
READY_FILE = "/content/.esmfold2_ready.json"
VENV_DIR = "/opt/fold-venvs/esmfold2"
VENV_PY = f"{VENV_DIR}/bin/python"

gpu_info = get_quick_gpu_info()
print(f"GPU: {gpu_info['name']} | {gpu_info['vram_gib']} GiB | {gpu_info['sm']} | Driver {gpu_info['driver']}")
if not gpu_info["available"]:
    raise RuntimeError("No NVIDIA GPU detected. Switch Colab Runtime to GPU.")
if gpu_info["vram_gib"] < 20.0:
    raise RuntimeError(f"ESMFold2 (ESMC-6B) requires >= 20 GiB VRAM (L4, A100, H100, or G4). Detected {gpu_info['name']} ({gpu_info['vram_gib']} GiB).")
if gpu_info["compute_cap"] < 8.0:
    raise RuntimeError(f"ESMFold2 requires bf16 support (compute capability >= 8.0). Detected {gpu_info['sm']}.")

global_settings = globals().get("global_settings", {})
global_settings["gpu_info"] = gpu_info

if os.path.isfile(READY_FILE) and os.path.isfile(VENV_PY) and not force_reinstall:
    with open(READY_FILE) as f:
        ready = json.load(f)
    print("ESMFold2 (esm 3.5.0) environment already ready.")
    global_settings["env_ready"] = ready
else:
    uv_bin = ensure_uv()
    if force_reinstall and os.path.isdir(VENV_DIR):
        shutil.rmtree(VENV_DIR)
    if not os.path.isdir(VENV_DIR):
        run_checked([uv_bin, "venv", "--python", "3.12", VENV_DIR])

    # esm 3.5.0 ships PyTorch >= 2.11 + Triton >= 3.6 with the built-in 'fused' backend
    run_checked([
        uv_bin, "pip", "install", "--python", VENV_PY,
        "esm==3.5.0", "nvidia-ml-py", "requests",
        "git+https://github.com/JKourelis/ipSAE_batch.git",
    ])

    verify = subprocess.run(
        [VENV_PY, "-c", "import torch, esm; from esm.models.esmfold2 import EsmFold2Model; print(torch.__version__, torch.cuda.is_available())"],
        capture_output=True, text=True, timeout=60,
    )
    if verify.returncode != 0:
        raise RuntimeError(f"ESMFold2 verification failed: {verify.stderr[-400:]}")
    print("Verified ESMFold2:", verify.stdout.strip())

    ready = {
        "tool": "esmfold2",
        "version": "3.5.0",
        "venv_dir": VENV_DIR,
        "venv_python": VENV_PY,
        "ipsae_bin": f"{VENV_DIR}/bin/ipsae-batch",
        "gpu": gpu_info,
    }
    with open(READY_FILE, "w", encoding="utf-8") as f:
        json.dump(ready, f, indent=2)
    global_settings["env_ready"] = ready
    print("ESMFold2 setup complete (no kernel restart required).")
"""
    )

    cell3 = make_processor_cell("ESMFold2", ref_code, csv_code, runtime_code)

    cell4 = """#@title Cell 4: Configure ESMFold2 Prediction Parameters
model_variant = "biohub/ESMFold2-Fast"  #@param ["biohub/ESMFold2-Fast", "biohub/ESMFold2"]
#@markdown > `ESMFold2-Fast`: 24-layer single-sequence trunk (fastest). `ESMFold2`: 48-layer trunk with optional MSA support.
use_msa_for_full = False  #@param {type:"boolean"}
#@markdown > Only applies to `biohub/ESMFold2`: uses pre-computed `Colab_MSA` files or queries ColabFold API when enabled.
num_loops = 20  #@param {type:"integer"}
num_sampling_steps = 100  #@param {type:"integer"}
num_diffusion_samples = 1  #@param {type:"integer"}
seeds = "42"  #@param {type:"string"}
msa_max_depth = 1024  #@param {type:"integer"}
enable_ipsae = True  #@param {type:"boolean"}
ipsae_png = False  #@param {type:"boolean"}
skip_existing = True  #@param {type:"boolean"}

parsed_seeds = [int(s.strip()) for s in seeds.split(",") if s.strip().isdigit()] or [42]
global_settings["config"] = {
    "model_variant": model_variant,
    "use_msa": bool(use_msa_for_full and model_variant == "biohub/ESMFold2"),
    "num_loops": int(num_loops),
    "num_sampling_steps": int(num_sampling_steps),
    "num_diffusion_samples": int(num_diffusion_samples),
    "seeds": parsed_seeds,
    "msa_max_depth": int(msa_max_depth),
    "enable_ipsae": bool(enable_ipsae),
    "ipsae_png": bool(ipsae_png),
    "skip_existing": bool(skip_existing),
}
print("ESMFold2 config:", json.dumps(global_settings["config"], indent=2))
"""

    cell5 = """#@title Cell 5: Run Persistent ESMFold2 Batch, Export & Single-Pass ipSAE
import json
import os
import time

ready = global_settings["env_ready"]
cfg = global_settings["config"]
jobs = global_settings["jobs"]
drive_dir = global_settings.get("drive_output_dir", "")
cache_dir = global_settings.get("drive_cache_dir", "")

run_id = time.strftime("esmfold2_%Y%m%d_%H%M%S")
run_dir = f"/content/runs/{run_id}"
out_dir = os.path.join(run_dir, "predictions")
msa_cache_dir = "/content/colabfold_msa_cache"
os.makedirs(out_dir, exist_ok=True)
os.makedirs(msa_cache_dir, exist_ok=True)

msa_root = resolve_msa_root(global_settings.get("msa_folder", "")) if cfg["use_msa"] else ""

active_jobs = []
for job in jobs:
    if cfg["skip_existing"] and drive_dir and os.path.isfile(os.path.join(drive_dir, f"{job['name']}_results.zip")):
        print(f"  [SKIP] {job['name']} already archived in Drive.")
        continue
    active_jobs.append(job)

if not active_jobs:
    print("All jobs already completed.")
else:
    t_start = time.time()
    if msa_root:
        preflight_msa_summary(active_jobs, msa_root)
    active_jobs = sort_jobs_depth_aware(active_jobs, msa_root)
    client = ColabFoldMSAClient() if cfg["use_msa"] else None
    specs = []
    for job in active_jobs:
        msa_map = {}
        if cfg["use_msa"]:
            precomp_map, stats = find_precomputed_msas_for_job(job, msa_root) if msa_root else ({}, {"use_library": False})
            for ent in job["entities"]:
                if ent["type"] != "protein":
                    continue
                sha = ent["seq_sha256"]
                if sha in precomp_map:
                    msa_map[sha] = precomp_map[sha]
                elif not stats["use_library"]:
                    cached_a3m = os.path.join(msa_cache_dir, f"{sha[:16]}.a3m")
                    if not os.path.isfile(cached_a3m):
                        print(f"Fetching ColabFold MSA for {ent['user_name']} ({len(ent['sequence'])} aa)...")
                        txt, _ = client.search(ent["sequence"], mode="env")
                        with open(cached_a3m, "w", encoding="utf-8") as f:
                            f.write(txt)
                    msa_map[sha] = {"unpaired": cached_a3m, "paired": ""}
        specs.append(to_esmfold2_spec(job, msa_map=msa_map if msa_map else None))

    spec_file = os.path.join(run_dir, "esmfold2_batch.json")
    with open(spec_file, "w", encoding="utf-8") as f:
        json.dump({"config": cfg, "out_dir": out_dir, "jobs": specs}, f, indent=2)

    worker_script = os.path.join(run_dir, "esmfold2_worker.py")
    with open(worker_script, "w", encoding="utf-8") as f:
        f.write('''import gc, json, os, sys, time
import numpy as np
import torch
from esm.models.esmfold2 import (
    DNAInput,
    ESMFold2InputBuilder,
    EsmFold2Model,
    LigandInput,
    Modification,
    ProteinInput,
    RNAInput,
    StructurePredictionInput,
)
from esm.utils.structure.input_builder import PocketConditioning
from esm.utils.msa.msa import MSA

with open(sys.argv[1]) as f:
    payload = json.load(f)
cfg = payload["config"]
out_root = payload["out_dir"]

print(f"Loading {cfg['model_variant']} once onto CUDA...", flush=True)
t_load = time.time()
model = EsmFold2Model.from_pretrained(cfg["model_variant"], device="cuda").eval()
if hasattr(model, "set_kernel_backend"):
    try:
        model.set_kernel_backend("fused")
        print("Activated ESMFold2 Triton 'fused' kernel backend.", flush=True)
    except Exception as exc:
        print(f"Note: fused backend unavailable ({exc}); using default backend.", flush=True)
print(f"Model loaded in {time.time() - t_load:.1f}s.", flush=True)

builder = ESMFold2InputBuilder()

def save_af3_compatible_outputs(job_dir: str, stem: str, result, job_spec: dict) -> None:
    cif_path = os.path.join(job_dir, f"{stem}_model.cif")
    with open(cif_path, "w", encoding="utf-8") as cf:
        cf.write(result.complex.to_mmcif())

    ptm = float(result.ptm) if result.ptm is not None else 0.0
    iptm = float(result.iptm) if result.iptm is not None else 0.0
    mean_plddt = float(result.plddt.float().mean().item()) if result.plddt is not None else 0.0
    ranking = 0.8 * iptm + 0.2 * ptm if iptm > 0 else ptm
    summary = {
        "ptm": round(ptm, 4),
        "iptm": round(iptm, 4),
        "ranking_score": round(ranking, 4),
        "mean_plddt": round(mean_plddt, 4),
    }
    with open(os.path.join(job_dir, f"{stem}_summary_confidences.json"), "w", encoding="utf-8") as sf:
        json.dump(summary, sf, indent=2)

    conf = {}
    if result.pae is not None:
        conf["pae"] = np.round(result.pae.detach().float().cpu().numpy(), 2).tolist()
    if result.plddt is not None:
        arr = result.plddt.detach().float().cpu().numpy()
        scale = 100.0 if arr.max() <= 1.05 else 1.0
        conf["atom_plddts"] = np.round(arr * scale, 2).tolist()
    # Reconstruct token_chain_ids and token_res_ids for ipSAE_batch AlphaFold3 reader
    tok_chains, tok_res = [], []
    for item in job_spec["sequences"]:
        for cid in item["ids"]:
            if item["type"] in ("protein", "dna", "rna"):
                n = len(item["sequence"])
                tok_chains.extend([cid] * n)
                tok_res.extend(list(range(1, n + 1)))
            else:
                tok_chains.append(cid)
                tok_res.append(1)
    n_pae = len(conf["pae"]) if "pae" in conf else len(tok_chains)
    if len(tok_chains) == n_pae:
        conf["token_chain_ids"] = tok_chains
        conf["token_res_ids"] = tok_res
    with open(os.path.join(job_dir, f"{stem}_confidences.json"), "w", encoding="utf-8") as cf:
        json.dump(conf, cf)

for idx, job in enumerate(payload["jobs"], start=1):
    job_dir = os.path.join(out_root, job["name"])
    os.makedirs(job_dir, exist_ok=True)
    with open(os.path.join(job_dir, "chain_map.json"), "w", encoding="utf-8") as cmf:
        json.dump(job["chain_map"], cmf, indent=2)

    seq_objs = []
    for item in job["sequences"]:
        mods = [Modification(position=int(m["position"]), ccd=m["ccd"]) for m in item.get("modifications", [])] or None
        ids_arg = item["ids"][0] if len(item["ids"]) == 1 else list(item["ids"])
        if item["type"] == "protein":
            msa_obj = MSA.from_a3m(item["msa_path"]) if item.get("msa_path") else None
            seq_objs.append(ProteinInput(id=ids_arg, sequence=item["sequence"], modifications=mods, msa=msa_obj))
        elif item["type"] == "dna":
            seq_objs.append(DNAInput(id=ids_arg, sequence=item["sequence"], modifications=mods))
        elif item["type"] == "rna":
            seq_objs.append(RNAInput(id=ids_arg, sequence=item["sequence"], modifications=mods))
        elif item["type"] == "ligand":
            if item.get("ccd"):
                seq_objs.append(LigandInput(id=ids_arg, ccd=item["ccd"]))
            else:
                seq_objs.append(LigandInput(id=ids_arg, smiles=item["smiles"]))

    pocket_obj = None
    if job.get("pocket"):
        pocket_obj = PocketConditioning(
            binder_chain_id=job["pocket"]["binder"],
            contacts=[(c, int(r)) for c, r in job["pocket"]["contacts"]],
        )
    spi = StructurePredictionInput(sequences=seq_objs, pocket=pocket_obj)

    for seed in cfg["seeds"]:
        t0 = time.time()
        print(f"[{idx}/{len(payload['jobs'])}] Folding {job['name']} (seed={seed})...", flush=True)
        try:
            res = builder.fold(
                model,
                spi,
                num_loops=cfg["num_loops"],
                num_sampling_steps=cfg["num_sampling_steps"],
                num_diffusion_samples=cfg["num_diffusion_samples"],
                seed=int(seed),
                msa_max_depth=cfg["msa_max_depth"],
                complex_id=job["name"],
            )
            res_list = res if isinstance(res, list) else [res]
            for s_idx, r in enumerate(res_list):
                stem = f"{job['name']}_seed-{seed}_sample-{s_idx}"
                save_af3_compatible_outputs(job_dir, stem, r, job)
            ptm_v = float(res_list[0].ptm) if res_list[0].ptm is not None else 0.0
            iptm_v = float(res_list[0].iptm) if res_list[0].iptm is not None else 0.0
            print(f"   Done in {time.time() - t0:.1f}s (pTM={ptm_v:.3f}, ipTM={iptm_v:.3f})", flush=True)
        except Exception as exc:
            print(f"   [ERROR] {job['name']} seed={seed} failed: {exc}", flush=True)
        finally:
            gc.collect()
            torch.cuda.empty_cache()
''')

    env = os.environ.copy()

    print(f"Launching persistent ESMFold2 worker for {len(active_jobs)} job(s)...")
    rc, tail = run_process_with_timeout([ready["venv_python"], worker_script, spec_file], env=env, timeout_sec=7200)
    if rc != 0:
        print(f"[ERROR] ESMFold2 worker exited with code {rc}. Tail:")
        for l in tail[-20:]:
            print("  ", l)

    exporter = BackgroundExporter(drive_dir=drive_dir, zip_dir=os.path.join(run_dir, "zips"))
    for job in active_jobs:
        jdir = os.path.join(out_dir, job["name"])
        if os.path.isdir(jdir) and any(fn.endswith(".cif") for fn in os.listdir(jdir)):
            exporter.submit_job(job["name"], jdir)
    exported = exporter.wait_all()

    if cfg["enable_ipsae"]:
        run_ipsae_batch_once(out_dir, backend="alphafold3", ipsae_bin=ready["ipsae_bin"], drive_dir=drive_dir, ipsae_png=cfg["ipsae_png"])

    print(f"\\nESMFold2 batch complete in {time.time() - t_start:.1f}s. Exported {len(exported)} archive(s).")
"""

    return [
        ("markdown", cell0),
        ("code", cell1),
        ("code", cell2),
        ("code", cell3),
        ("code", cell4),
        ("code", cell5),
    ]
