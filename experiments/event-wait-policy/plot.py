"""Render the complete registered event-wait comparison with source provenance."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import tempfile

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "experiments/event-wait-policy/plan.json"
SOURCE = ROOT / "results/event-wait-policy/primary.csv"
DESTINATION = ROOT / "results/event-wait-policy/figures"
NAME = "event-wait-policy-ratios"
COLORS = {1536: "#0072B2", 3328: "#D55E00"}
MARKERS = {"split": "o", "fused": "D"}
CAPTION = (
    "Blocking/spin ratios for five matched seeds on one H100. CPU ratios use whole "
    "measured-burst main-thread seconds per normalized row, with a logarithmic axis. "
    "CUDA ratios use median coordinated event throughput. Dashed lines show the chosen "
    "0.50 CPU ceiling and 0.99 throughput floor. Every split/fused observation is retained. "
    "Small horizontal offsets separate conditions within each seed. Individual seeds are "
    "shown without confidence intervals."
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_points(source):
    data = source.read_bytes()
    plan_data = PLAN.read_bytes()
    plan = json.loads(plan_data)
    if (plan["shapes"] != [[1536, 4096], [3328, 4096]]
            or plan["timing_seeds"] != list(range(6201, 6206))
            or plan["cpu_per_row_ratio_ceiling"] != 0.5
            or plan["cuda_rate_ratio_floor"] != 0.99):
        raise ValueError("Figure expects the registered two-shape, five-seed comparison")
    rows = list(csv.DictReader(io.StringIO(data.decode())))
    expected = {
        (shape[0], shape[1], seed, backend)
        for shape in plan["shapes"] for seed in plan["timing_seeds"]
        for backend in MARKERS
    }
    keys = [(int(r["rows"]), int(r["width"]), int(r["seed"]), r["backend_label"]) for r in rows]
    complete = sum(r["complete_policy_pair"] == "True" for r in rows)
    if len(rows) != 20 or set(keys) != expected or len(set(keys)) != 20 or complete != 20:
        raise ValueError(f"Figure requires all 20 complete seed/backend pairs; found {complete}")
    points = []
    for row in rows:
        cpu, cuda = float(row["cpu_per_row_ratio"]), float(row["cuda_rate_ratio"])
        if row["evaluable"] != "True" or not math.isfinite(cpu) or not math.isfinite(cuda):
            raise ValueError("Every plotted ratio must be evaluable and finite")
        if cpu <= 0 or cuda <= 0:
            raise ValueError("The logarithmic CPU axis and rate ratios require positive values")
        points.append(dict(
            rows=int(row["rows"]), width=int(row["width"]), seed=int(row["seed"]),
            backend=row["backend_label"], cpu_per_row_ratio=cpu, cuda_rate_ratio=cuda,
        ))
    points.sort(key=lambda p: (p["rows"], p["backend"], p["seed"]))
    return points, data, plan_data


def render(source, destination):
    points, source_data, plan_data = read_points(source)
    cache = ROOT / ".lab/event-wait-policy/matplotlib-cache"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter

    destination.mkdir(parents=True, exist_ok=True)
    style = {
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#777777", "text.color": "#202020",
        "axes.labelcolor": "#303030", "xtick.color": "#444444",
        "ytick.color": "#444444", "svg.hashsalt": NAME,
    }
    seeds = list(range(6201, 6206))
    offsets = {(1536, "split"): -0.18, (1536, "fused"): -0.06,
               (3328, "split"): 0.06, (3328, "fused"): 0.18}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(10.7, 5.2))
        handles = []
        for rows in COLORS:
            for backend, marker in MARKERS.items():
                group = [p for p in points if p["rows"] == rows and p["backend"] == backend]
                x = [seeds.index(p["seed"]) + offsets[rows, backend] for p in group]
                for index, metric in enumerate(("cpu_per_row_ratio", "cuda_rate_ratio")):
                    handle = axes[index].scatter(
                        x, [p[metric] for p in group], marker=marker, s=49,
                        facecolors=COLORS[rows] if backend == "split" else "white",
                        edgecolors=COLORS[rows], linewidths=1.3, zorder=3,
                        label=f"{rows:,} rows · {backend}",
                    )
                    if index == 0:
                        handles.append(handle)
        axes[0].set_yscale("log")
        cpu = [p["cpu_per_row_ratio"] for p in points]
        axes[0].set_ylim(min(min(cpu) * 0.65, 0.4), max(max(cpu) * 1.25, 1.12))
        axes[0].yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        axes[0].yaxis.set_minor_formatter(NullFormatter())
        cuda = [p["cuda_rate_ratio"] for p in points]
        lower, upper = min(min(cuda), 0.99), max(max(cuda), 1.0)
        margin = max((upper - lower) * 0.2, 0.002)
        axes[1].set_ylim(lower - margin, upper + margin)
        axes[1].yaxis.set_major_locator(MaxNLocator(nbins=6))
        for axis, threshold in zip(axes, (0.5, 0.99), strict=True):
            axis.axhline(1, color="#bbbbbb", linestyle=":", linewidth=1, zorder=1)
            axis.axhline(threshold, color="#505050", linestyle="--", linewidth=1.25, zorder=2)
            axis.set_xlim(-0.5, 4.5)
            axis.set_xticks(range(5), [str(seed) for seed in seeds])
            axis.set_xlabel("Timing seed")
            axis.grid(axis="y", which="major", color="#e5e5e5", linewidth=0.7, zorder=0)
            axis.text(0.98, threshold, f"Chosen threshold {threshold:.2f}",
                      transform=axis.get_yaxis_transform(), ha="right", va="bottom", fontsize=9,
                      bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1.5))
        axes[0].set_title("Measured-burst main-thread CPU", pad=12)
        axes[0].set_ylabel("CPU seconds per normalized row\n(blocking / spin, log scale)")
        axes[1].set_title("Coordinated CUDA-event throughput", pad=12)
        axes[1].set_ylabel("Coordinated rows/s\n(blocking / spin)")
        fig.suptitle("Blocking versus spin end-event waits", fontsize=14, y=0.98)
        fig.text(0.5, 0.90, "BF16 projection chain · feature width 4,096 · five matched seeds",
                 ha="center", fontsize=10, color="#555555")
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.055), ncol=4,
                   frameon=False, fontsize=9.5)
        fig.subplots_adjust(left=0.09, right=0.98, top=0.79, bottom=0.25, wspace=0.34)
        with tempfile.TemporaryDirectory(prefix=".render-", dir=destination) as temporary:
            stage = Path(temporary)
            png, svg = stage / (NAME + ".png"), stage / (NAME + ".svg")
            fig.savefig(png, dpi=220, facecolor="white", metadata={"Description": CAPTION})
            fig.savefig(svg, facecolor="white", metadata={"Date": None, "Title": "Blocking versus spin end-event waits", "Description": CAPTION})
            plt.close(fig)
            source_name = str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else source.name
            metadata = dict(
                source_primary=source_name, source_primary_sha256=sha(source_data),
                plan_sha256=sha(plan_data), script_sha256=sha(Path(__file__).read_bytes()),
                generated_utc=datetime.now(timezone.utc).isoformat(), caption=CAPTION,
                python_version=platform.python_version(), matplotlib_version=matplotlib.__version__,
                png_dpi=220, cpu_axis_scale="log", points_per_panel=len(points),
                chosen_cpu_ratio_ceiling=0.5, chosen_cuda_rate_ratio_floor=0.99,
                points=points, output_sha256={png.name: sha(png.read_bytes()), svg.name: sha(svg.read_bytes())},
            )
            sidecar = stage / (NAME + ".json")
            sidecar.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            checksums = {
                os.path.relpath(source, destination): sha(source_data),
                os.path.relpath(PLAN, destination): sha(plan_data),
                os.path.relpath(Path(__file__).resolve(), destination): sha(Path(__file__).read_bytes()),
                png.name: sha(png.read_bytes()), svg.name: sha(svg.read_bytes()),
                sidecar.name: sha(sidecar.read_bytes()),
            }
            inventory = stage / "SHA256SUMS"
            inventory.write_text("".join(value + "  " + name + "\n" for name, value in sorted(checksums.items())), encoding="utf-8")
            for artifact in (png, svg, sidecar, inventory):
                os.replace(artifact, destination / artifact.name)
    print(f"Saved PNG, SVG, provenance sidecar and SHA inventory for {len(points)} complete observations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DESTINATION)
    args = parser.parse_args()
    render(args.input.resolve(), args.output_dir.resolve())
