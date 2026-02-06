#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import nbformat
from nbconvert import HTMLExporter
from nbconvert.preprocessors import ExecutePreprocessor


def repo_root_from_here() -> Path:
    return Path(__file__).resolve().parents[1]


def run_one(
    notebook_path: Path,
    output_dir: Path,
    timeout: int,
    kernel: str,
    allow_errors: bool,
) -> tuple[bool, Path, Path]:
    nb = nbformat.read(notebook_path, as_version=4)

    ep = ExecutePreprocessor(timeout=int(timeout), kernel_name=kernel, allow_errors=bool(allow_errors))
    ep.preprocess(nb, {"metadata": {"path": str(notebook_path.parent)}})

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = notebook_path.stem

    executed_path = output_dir / f"{stem}.executed.ipynb"
    nbformat.write(nb, executed_path)

    html_exporter = HTMLExporter()
    html_data, _ = html_exporter.from_notebook_node(nb)
    html_path = output_dir / f"{stem}.report.html"
    html_path.write_text(html_data, encoding="utf-8")

    # If allow_errors=True, still detect and fail at the end
    has_error = False
    for cell in nb.cells:
        if cell.get("cell_type") != "code":
            continue
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                has_error = True
                break
        if has_error:
            break

    return (not has_error), executed_path, html_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Execute notebooks and export HTML reports.")
    ap.add_argument("notebooks", nargs="*", default=["02_feature_engineering.ipynb"])
    ap.add_argument("--output-dir", default="notebook_outputs")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--kernel", default="python3")
    ap.add_argument("--allow-errors", action="store_true")
    args = ap.parse_args()

    root = repo_root_from_here()
    out_dir = (root / args.output_dir).resolve()

    print("=" * 60)
    print("run_notebook")
    print(f"root: {root}")
    print(f"out:  {out_dir}")
    print("=" * 60)

    ok_all = True
    for nb_rel in args.notebooks:
        nb_path = (root / nb_rel).resolve()
        if not nb_path.exists():
            print(f"\n- {nb_rel}: not found")
            ok_all = False
            continue

        print(f"\n- {nb_rel}")
        ok, executed_path, html_path = run_one(
            notebook_path=nb_path,
            output_dir=out_dir,
            timeout=args.timeout,
            kernel=args.kernel,
            allow_errors=args.allow_errors,
        )
        print(f"  ipynb: {executed_path.relative_to(root)}")
        print(f"  html:  {html_path.relative_to(root)}")
        print(f"  ok:    {ok}")
        ok_all = ok_all and ok

    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
