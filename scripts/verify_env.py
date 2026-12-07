"""Verify local Python, PyTorch (CUDA/MPS/CPU), NLP packages, and tsp_mst imports.

Run via:
    uv run verify-env
"""

from __future__ import annotations

import importlib
import platform
import sys
from typing import Any

from rich.console import Console
from rich.table import Table


REQUIRED_PACKAGES: list[tuple[str, str]] = [
    ("numpy", "NumPy"),
    ("scipy", "SciPy"),
    ("sklearn", "scikit-learn"),
    ("matplotlib", "Matplotlib"),
    ("torch", "PyTorch"),
    ("transformers", "Transformers"),
    ("accelerate", "Accelerate"),
    ("sentence_transformers", "Sentence-Transformers"),
    ("tiktoken", "tiktoken"),
    ("safetensors", "safetensors"),
    ("rich", "Rich"),
    ("tsp_mst", "tsp_mst (local package)"),
]


def detect_hardware() -> dict[str, Any]:
    """Collect OS, Python, CPU, and PyTorch accelerator diagnostics."""
    info: dict[str, Any] = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "accelerator": "cpu",
        "device_name": "CPU",
        "cuda_available": False,
        "cuda_version": None,
        "mps_available": False,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_version"] = torch.version.cuda
        mps_backend = getattr(torch.backends, "mps", None)
        info["mps_available"] = bool(mps_backend is not None and mps_backend.is_available())

        if info["cuda_available"]:
            info["accelerator"] = "cuda"
            info["device_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["vram_gb"] = round(props.total_memory / (1024**3), 2)
        elif info["mps_available"]:
            info["accelerator"] = "mps"
            info["device_name"] = "Apple Silicon MPS"
    except Exception as exc:  # pragma: no cover
        info["torch_error"] = str(exc)

    return info


def run_gpu_smoke_test() -> str:
    """Run a tiny tensor matmul on the active accelerator to confirm kernels execute."""
    import torch

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    a = torch.randn((128, 128), device=device)
    b = torch.randn((128, 128), device=device)
    c = a @ b
    if device.type == "cuda":
        torch.cuda.synchronize()
    return f"OK ({device.type}, checksum={float(c.sum().item()):.2f})"


def main() -> None:
    console = Console()
    console.rule("[bold cyan]TSP/MST -> LLM Environment Check[/bold cyan]")

    hw = detect_hardware()
    hw_table = Table(title="Runtime & Hardware", show_header=True, header_style="bold magenta")
    hw_table.add_column("Property", style="cyan")
    hw_table.add_column("Value")
    for key in (
        "os",
        "python",
        "torch_version",
        "accelerator",
        "device_name",
        "cuda_available",
        "cuda_version",
        "vram_gb",
        "mps_available",
    ):
        if key in hw and hw[key] is not None:
            hw_table.add_row(key, str(hw[key]))
    console.print(hw_table)

    pkg_table = Table(title="Packages", show_header=True, header_style="bold magenta")
    pkg_table.add_column("Package", style="cyan")
    pkg_table.add_column("Version")
    pkg_table.add_column("Status")

    missing = 0
    for module_name, label in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(module_name)
            version = getattr(mod, "__version__", "installed")
            pkg_table.add_row(label, str(version), "[green]OK[/green]")
        except Exception as exc:
            missing += 1
            pkg_table.add_row(label, "-", f"[red]MISSING ({exc})[/red]")

    console.print(pkg_table)

    if missing == 0:
        try:
            smoke = run_gpu_smoke_test()
            console.print(f"[bold green]Tensor smoke test:[/bold green] {smoke}")
        except Exception as exc:
            console.print(f"[bold red]Tensor smoke test failed:[/bold red] {exc}")
            sys.exit(1)
        console.print("[bold green]Environment is ready for Phase 1B benchmarks.[/bold green]")
    else:
        console.print(
            f"[bold red]{missing} package(s) failed to import.[/bold red] "
            "Run `uv sync` and retry."
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
