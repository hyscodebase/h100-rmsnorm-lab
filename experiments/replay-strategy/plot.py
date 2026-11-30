"""Render the complete registered replay-group comparison and its provenance."""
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
PLAN = ROOT / "experiments/replay-strategy/plan.json"
SOURCE = ROOT / "results/replay-strategy/primary.csv"
DESTINATION = ROOT / "results/replay-strategy/figures"
NAME = "replay-strategy-ratios"
COLORS = {
    (1536, "r1"): "#0072B2", (1536, "r8"): "#009E73",
    (3328, "r1"): "#D55E00", (3328, "r8"): "#CC79A7",
}
MARKERS = {"split": "o", "fused": "D"}
CAPTION = (
    "R1 and R8 ratios against R32 blocking for three matched seeds on one H100. "
    "CPU ratios use captured measured-burst main-thread seconds per normalized row, "
    "excluding between-burst bookkeeping. Wall and CUDA ratios use median period "
    "throughput. Dashed lines show the chosen CPU ceiling 0.50 and rate floors 0.99. "
    "Every split/fused observation is retained. Horizontal offsets separate conditions "
    "within each seed. The R1 and R8 comparisons share their within-seed R32 reference. "
    "Individual matched seeds are shown without confidence intervals."
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_points(source):
    data = source.read_bytes()
    plan_data = PLAN.read_bytes()
    plan = json.loads(plan_data)
    if (plan["shapes"] != [[1536, 4096], [3328, 4096]]
            or plan["timing_seeds"] != [6301, 6302, 6303]
            or plan["replay_counts"] != {"r1": 1, "r8": 8, "r32": 32}
            or plan["cpu_per_row_ratio_ceiling"] != 0.5
            or plan["wall_rate_ratio_floor"] != 0.99
            or plan["cuda_rate_ratio_floor"] != 0.99):
        raise ValueError("Figure expects the registered two-shape, three-seed replay comparison")
    rows = list(csv.DictReader(io.StringIO(data.decode())))
    expected = {
        (shape[0], shape[1], seed, candidate, backend)
        for shape in plan["shapes"] for seed in plan["timing_seeds"]
        for candidate in ("r1", "r8") for backend in MARKERS
    }
    keys = [(int(r["rows"]), int(r["width"]), int(r["seed"]), r["candidate_strategy"], r["backend_label"])
            for r in rows]
    complete = sum(r["complete_strategy_pair"] == "True" for r in rows)
    if len(rows) != 24 or set(keys) != expected or len(set(keys)) != 24 or complete != 24:
        raise ValueError(f"Figure requires all 24 registered complete candidate/backend pairs; found {complete}")
    points = []
    for row in rows:
        if row["evaluable"] != "True" or row["reference_strategy"] != "r32":
            raise ValueError("Every candidate comparison must be evaluable against R32")
        values = {name: float(row[name]) for name in ("cpu_per_row_ratio", "wall_rate_ratio", "cuda_rate_ratio")}
        if any(not math.isfinite(value) or value <= 0 for value in values.values()):
            raise ValueError("The logarithmic CPU axis and throughput ratios require finite positive values")
        points.append(dict(
            rows=int(row["rows"]), width=int(row["width"]), seed=int(row["seed"]),
            candidate_strategy=row["candidate_strategy"], reference_strategy="r32",
            backend=row["backend_label"], **values,
        ))
    points.sort(key=lambda p: (p["rows"], p["candidate_strategy"], p["backend"], p["seed"]))
    return points, data, plan_data


def render(source, destination):
    points, source_data, plan_data = read_points(source)
    cache = ROOT / ".lab/replay-strategy/matplotlib-cache"
    cache.mkdir(parents=True, exist_ok=True)
    xdg_cache = cache.parent / "xdg-cache"
    (xdg_cache / "fontconfig").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache))
    os.environ.setdefault("XDG_CACHE_HOME", str(xdg_cache))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter

    destination.mkdir(parents=True, exist_ok=True)
    seeds = [6301, 6302, 6303]
    conditions = [(rows, candidate, backend) for rows, candidate in COLORS for backend in MARKERS]
    offsets = {condition: (index - 3.5) * 0.09 for index, condition in enumerate(conditions)}
    style = {
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#777777", "text.color": "#202020",
        "axes.labelcolor": "#303030", "xtick.color": "#444444",
        "ytick.color": "#444444", "svg.hashsalt": NAME,
    }
    metrics = ("cpu_per_row_ratio", "wall_rate_ratio", "cuda_rate_ratio")
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.6))
        handles = []
        for rows, candidate, backend in conditions:
            group = [p for p in points if (p["rows"], p["candidate_strategy"], p["backend"])
                     == (rows, candidate, backend)]
            x = [seeds.index(p["seed"]) + offsets[rows, candidate, backend] for p in group]
            color = COLORS[rows, candidate]
            for index, metric in enumerate(metrics):
                handle = axes[index].scatter(
                    x, [p[metric] for p in group], marker=MARKERS[backend], s=42,
                    facecolors=color if backend == "split" else "white",
                    edgecolors=color, linewidths=1.2, zorder=3,
                    label=f"{rows:,} rows · {candidate.upper()} · {backend}",
                )
                if index == 0:
                    handles.append(handle)
        cpu = [p["cpu_per_row_ratio"] for p in points]
        axes[0].set_yscale("log")
        axes[0].set_ylim(min(min(cpu) * 0.65, 0.4), max(max(cpu) * 1.25, 1.12))
        axes[0].yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        axes[0].yaxis.set_minor_formatter(NullFormatter())
        for index, metric in enumerate(metrics[1:], start=1):
            values = [p[metric] for p in points]
            lower, upper = min(min(values), 0.99), max(max(values), 1.0)
            margin = max((upper - lower) * 0.2, 0.002)
            axes[index].set_ylim(lower - margin, upper + margin)
            axes[index].yaxis.set_major_locator(MaxNLocator(nbins=5))
        for axis, threshold in zip(axes, (0.5, 0.99, 0.99), strict=True):
            axis.axhline(1, color="#bbbbbb", linestyle=":", linewidth=1, zorder=1)
            axis.axhline(threshold, color="#505050", linestyle="--", linewidth=1.2, zorder=2)
            axis.set_xlim(-0.6, 2.6)
            axis.set_xticks(range(3), [str(seed) for seed in seeds])
            axis.set_xlabel("Timing seed")
            axis.grid(axis="y", which="major", color="#e5e5e5", linewidth=0.7, zorder=0)
            limit = "ceiling" if threshold == 0.5 else "floor"
            axis.text(0.5, -0.23, f"Chosen {limit} {threshold:.2f}",
                      transform=axis.transAxes, ha="center", va="top", fontsize=9, color="#555555")
        axes[0].set_title("Captured measured-burst CPU", pad=12)
        axes[0].set_ylabel("Main-thread CPU / normalized row\n(candidate / R32, log scale)")
        axes[1].set_title("Wall throughput", pad=12)
        axes[1].set_ylabel("Normalized rows/s\n(candidate / R32)")
        axes[2].set_title("Coordinated CUDA-event throughput", pad=12)
        axes[2].set_ylabel("Coordinated rows/s\n(candidate / R32)")
        fig.suptitle("Replay-group ratios against R32 blocking", fontsize=14, y=0.98)
        fig.text(0.5, 0.90, "One H100 · BF16 feature width 4,096 · three matched seeds · blocking end-event waits",
                 ha="center", fontsize=10, color="#555555")
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.035), ncol=4,
                   frameon=False, fontsize=9.3, columnspacing=2.1)
        fig.text(0.5, 0.015, "CPU captures Replay.burst intervals and excludes between-burst bookkeeping.",
                 ha="center", fontsize=8.5, color="#555555")
        fig.subplots_adjust(left=0.065, right=0.985, top=0.79, bottom=0.29, wspace=0.32)
        with tempfile.TemporaryDirectory(prefix=".render-", dir=destination) as temporary:
            stage = Path(temporary)
            png, svg = stage / (NAME + ".png"), stage / (NAME + ".svg")
            fig.savefig(png, dpi=220, facecolor="white", metadata={"Description": CAPTION})
            fig.savefig(svg, facecolor="white", metadata={"Date": None, "Title": "Replay-group ratios against R32 blocking", "Description": CAPTION})
            plt.close(fig)
            source_name = str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else source.name
            metadata = dict(
                source_primary=source_name, source_primary_sha256=sha(source_data),
                plan_sha256=sha(plan_data), script_sha256=sha(Path(__file__).read_bytes()),
                generated_utc=datetime.now(timezone.utc).isoformat(), caption=CAPTION,
                python_version=platform.python_version(), matplotlib_version=matplotlib.__version__,
                png_dpi=220, cpu_axis_scale="log", points_per_panel=len(points),
                cpu_scope="Captured measured Replay.burst main-thread intervals, excluding between-burst bookkeeping",
                shared_reference_strategy="r32", chosen_cpu_ratio_ceiling=0.5,
                chosen_wall_rate_ratio_floor=0.99, chosen_cuda_rate_ratio_floor=0.99,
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
