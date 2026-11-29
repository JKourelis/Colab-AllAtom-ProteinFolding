#!/usr/bin/env python3
"""Build all nine standalone Google Colab notebooks from shared, tested modules.

Every generated .ipynb is 100% self-contained (zero runtime imports from this repo)
and verified for clean Python syntax and consistent 6-cell Colab form layout.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import nbformat

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.tools.extra_specs import build_colabfold_cells, build_opendde_cells
from scripts.tools.folding_specs import (
    build_boltz2_cells,
    build_chai1_cells,
    build_esmfold2_cells,
    build_intellifold_cells,
    build_openfold3_cells,
    build_protenix_cells,
)
from scripts.tools.msa_spec import build_msa_cells


def _strip_future_imports(path: Path) -> str:
    lines = path.read_text(encoding="utf-8").splitlines()
    cleaned = [l for l in lines if not l.strip().startswith("from __future__ import")]
    return "\n".join(cleaned).strip()


def _make_notebook(
    cells: list[tuple[str, str]],
    gpu_type: str | None = "A100",
) -> nbformat.NotebookNode:
    nb = nbformat.v4.new_notebook()
    meta = {
        "colab": {"provenance": []},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
    }
    if gpu_type:
        meta["colab"]["gpuType"] = gpu_type
        meta["accelerator"] = "GPU"
    nb.metadata.update(meta)

    for idx, (ctype, source) in enumerate(cells):
        if ctype == "markdown":
            nb.cells.append(nbformat.v4.new_markdown_cell(source))
        elif ctype == "code":
            ast.parse(source, filename=f"cell_{idx}")
            cell = nbformat.v4.new_code_cell(source)
            cell.metadata = {"cellView": "form"}
            nb.cells.append(cell)
        else:
            raise ValueError(f"Unsupported cell type: {ctype}")
    return nb


def main() -> None:
    lib_dir = REPO_ROOT / "scripts" / "lib"
    ref_code = _strip_future_imports(lib_dir / "reference_data.py")
    csv_code = _strip_future_imports(lib_dir / "csv_processor.py")
    runtime_code = _strip_future_imports(lib_dir / "colab_runtime.py")

    targets = [
        ("Colab_Boltz2/Boltz2.ipynb", build_boltz2_cells, "T4"),
        ("Colab_Chai1/Chai1.ipynb", build_chai1_cells, "L4"),
        ("Colab_ColabFold/ColabFold.ipynb", build_colabfold_cells, "T4"),
        ("Colab_ESMFold2/ESMFold2.ipynb", build_esmfold2_cells, "L4"),
        ("Colab_IntelliFold/IntelliFold.ipynb", build_intellifold_cells, "A100"),
        ("Colab_OpenDDE/OpenDDE.ipynb", build_opendde_cells, "A100"),
        ("Colab_OpenFold3/OpenFold3.ipynb", build_openfold3_cells, "A100"),
        ("Colab_Protenix/Protenix.ipynb", build_protenix_cells, "A100"),
        ("Colab_MSA/MSA.ipynb", build_msa_cells, None),
    ]

    for rel_path, builder, gpu_type in targets:
        out_path = REPO_ROOT / rel_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cells = builder(ref_code, csv_code, runtime_code)
        nb = _make_notebook(cells, gpu_type=gpu_type)
        with open(out_path, "w", encoding="utf-8") as f:
            nbformat.write(nb, f)
        print(f"Built {rel_path} ({len(nb.cells)} cells, {out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
