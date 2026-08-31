from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("IPYTHONDIR", str(ROOT / ".ipython-cache"))

import nbformat
from nbclient import NotebookClient


NOTEBOOKS = [
    ROOT / "notebooks" / "01_portfolio_overview.ipynb",
    ROOT / "notebooks" / "02_performance_and_risk.ipynb",
    ROOT / "notebooks" / "03_portfolio_analysis.ipynb",
]


def main() -> None:
    for path in NOTEBOOKS:
        notebook = nbformat.read(path, as_version=4)
        client = NotebookClient(notebook, timeout=120, kernel_name="python3")
        client.execute(cwd=ROOT)
        for cell in notebook.cells:
            metadata = cell.get("metadata", {})
            metadata.pop("execution", None)
            cell["metadata"] = metadata
        nbformat.write(notebook, path)
        print(f"executed {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
