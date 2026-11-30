"""Render the complete native-window factorial, preserving every matched observation."""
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
PLAN = ROOT / "experiments/wait-replay-factorial/plan.json"
SOURCE = ROOT / "results/wait-replay-factorial"
DESTINATION = SOURCE / "figures"
NAME = "wait-replay-factorial"
ARMS = ("A", "B", "C", "D")
BACKENDS = {
    "split": "triton_two_kernel_add_8192",
    "fused": "triton_8warps_out_of_place",
}
COLORS = {"A": "#0072B2", "B": "#D55E00", "C": "#009E73", "D": "#CC79A7"}
MARKERS = {"split": "o", "fused": "D"}
METRICS = {"wall_rate_ratio": ("Wall", "#0072B2"), "cuda_rate_ratio": ("CUDA event", "#D55E00")}
CAPTION = (
    "Native-window wait-policy/replay factorial on one H100 with four matched input seeds. "
    "A is R32 spin, B is R32 blocking, C is selected-R spin and D is selected-R blocking. "
    "CPU is calling-thread time across the historical collect_window invocation, including "
    "native burst execution and between-burst collector bookkeeping, divided by actual "
    "normalized rows across each backend's two measured periods. It excludes setup, cgroup "
    "reads and outer diagnostic metadata. Per-burst CPU was not collected. Every split/fused "
    "arm/seed point is shown. Primary D/A CPU uses the chosen 0.50 ceiling. Wall and coordinated "
    "CUDA-event median-period rate ratios use the chosen 0.99 floor. The interaction "
    "I=(Y_D-Y_C)-(Y_B-Y_A) is descriptive CPU ns/row with a zero reference and no acceptance "
    "threshold. Horizontal offsets separate conditions within seeds. All four arms use the "
    "native burst implementation. Seeds share a single device/session context. There are "
    "no confidence intervals or independent-device sample claims."
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def finite(row, field, *, positive=False, nonnegative=False):
    try:
        value = float(row[field])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Missing numeric figure field " + field) from exc
    if not math.isfinite(value) or (positive and value <= 0) or (nonnegative and value < 0):
        raise ValueError("Invalid numeric figure field " + field)
    return value


def close(actual, expected, field):
    if not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError("Cross-table figure value differs for " + field)


def csv_rows(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"))))


def indexed(rows, expected, arm=False):
    output = {}
    for row in rows:
        backend = row["backend_label"]
        if backend not in BACKENDS or row["backend"] != BACKENDS[backend]:
            raise ValueError("Figure backend identity differs")
        key = (int(row["rows"]), int(row["width"]), int(row["seed"]), backend)
        if arm:
            key += (row["arm"],)
        if key in output:
            raise ValueError("Duplicate figure observation")
        output[key] = row
    if set(output) != expected:
        raise ValueError("Figure requires every registered seed/backend/arm observation")
    return output


def load_inputs(source):
    names = ("arm-rates.csv", "primary.csv", "factorial.csv", "summary.json", "units.csv", "source-pin.json")
    payloads = {source / name: (source / name).read_bytes() for name in names}
    plan_data = PLAN.read_bytes()
    payloads[PLAN] = plan_data
    plan = json.loads(plan_data)
    summary = json.loads(payloads[source / "summary.json"])
    pin = json.loads(payloads[source / "source-pin.json"])
    if (plan.get("registered") is not True or plan["selection"]["state"] != "final"
            or len(plan["shapes"]) != 1 or plan["timing_seeds"] != [6401, 6402, 6403, 6404]
            or plan["qualification_seed"] != 6400 or plan["modes"] != list(ARMS)
            or plan["period_seconds"] != 60 or plan["warmup_seconds"] != 1
            or plan["observation_profile"] != "window_only"
            or plan["cpu_per_row_ratio_ceiling"] != .50
            or plan["wall_rate_ratio_floor"] != .99 or plan["cuda_rate_ratio_floor"] != .99):
        raise ValueError("Figure expects the registered one-shape, four-seed native-window factorial")
    if (summary["state"] != "complete" or summary["timing_units"] != 16
            or summary["registered_timing_units"] != 16 or summary["qualification_units"] != 4
            or summary["registered_qualification_units"] != 4 or summary["complete_arm_sets"] != 4
            or summary["missing_units"] or summary["failed_units"]):
        raise ValueError("Figure requires all 16 timing units and four qualifications before any output")
    if (summary["observation_profile"] != "window_only"
            or summary["primary_cpu_scope"] != "historical_collect_window"
            or summary["campaign_revision"] != pin["campaign_revision"]
            or pin["controller"]["experiments/wait-replay-factorial/plan.json"] != sha(plan_data)):
        raise ValueError("Figure source pin or native CPU scope differs")
    rows, width = plan["shapes"][0]
    selected = plan["selection"]["selected_replays"][f"r{rows}-w{width}"]
    if selected not in (1, 8):
        raise ValueError("Figure selected replay count differs")
    expected = {(rows, width, seed, backend) for seed in plan["timing_seeds"] for backend in BACKENDS}
    arms = indexed(csv_rows(payloads[source / "arm-rates.csv"]),
                   {(*key, arm) for key in expected for arm in ARMS}, arm=True)
    primary = indexed(csv_rows(payloads[source / "primary.csv"]), expected)
    factorial = indexed(csv_rows(payloads[source / "factorial.csv"]), expected)
    units = csv_rows(payloads[source / "units.csv"])
    expected_units = {(arm, rows, width, seed) for arm in ARMS for seed in (6400, *plan["timing_seeds"])}
    unit_keys = [(unit["arm"], int(unit["rows"]), int(unit["width"]), int(unit["seed"])) for unit in units]
    if len(units) != 20 or set(unit_keys) != expected_units or len(set(unit_keys)) != 20:
        raise ValueError("Figure requires all 20 unique measured unit receipts")
    if any(unit["status"] != "measured" or unit["campaign_revision"] != pin["campaign_revision"] for unit in units):
        raise ValueError("Figure source units are unsuccessful or use another controller")
    arm_points, paired_points = [], []
    for key in sorted(expected):
        p, f = primary[key], factorial[key]
        if (any(p[field] != "True" for field in ("complete_arm_set", "complete_primary_pair", "evaluable"))
                or f["complete_arm_set"] != "True" or p["reference_arm"] != "A" or p["candidate_arm"] != "D"):
            raise ValueError("All eight primary/factorial rows must be complete and evaluable")
        y, wall, cuda = {}, {}, {}
        for arm in ARMS:
            value = arms[(*key, arm)]
            expected_R = 32 if arm in ("A", "B") else selected
            expected_policy = "blocking" if arm in ("B", "D") else "spin"
            if (value["primary_cpu_scope"] != "historical_collect_window"
                    or int(value["replays_per_stream"]) != expected_R
                    or value["requested_wait_policy"] != expected_policy
                    or value["campaign_revision"] != pin["campaign_revision"]):
                raise ValueError("Figure arm configuration or CPU scope differs")
            normalized = finite(value, "normalized_rows", positive=True)
            cpu = finite(value, "thread_cpu_seconds_per_row", nonnegative=True)
            close(cpu, finite(value, "thread_cpu_seconds", nonnegative=True) / normalized, "CPU normalization")
            close(cpu, finite(p, arm + "_thread_cpu_seconds_per_row", nonnegative=True), arm + " primary CPU")
            close(cpu * 1e9, finite(f, arm + "_thread_cpu_ns_per_row", nonnegative=True), arm + " factorial CPU")
            y[arm] = cpu * 1e9
            wall[arm] = finite(value, "wall_rows_s", positive=True)
            cuda[arm] = finite(value, "cuda_rows_s", positive=True)
            close(wall[arm], finite(p, arm + "_wall_rows_s", positive=True), arm + " wall rate")
            close(cuda[arm], finite(p, arm + "_cuda_rows_s", positive=True), arm + " CUDA rate")
            arm_points.append(dict(rows=rows, width=width, seed=key[2], backend=key[3], arm=arm,
                                   replays=expected_R, requested_wait_policy=expected_policy,
                                   cpu_ns_per_row=y[arm]))
        if y["A"] <= 0:
            raise ValueError("Primary reference CPU must be positive")
        ratios = dict(cpu_per_row_ratio=y["D"] / y["A"], wall_rate_ratio=wall["D"] / wall["A"],
                      cuda_rate_ratio=cuda["D"] / cuda["A"])
        for field, value in ratios.items():
            close(value, finite(p, field, nonnegative=True), field)
        interaction = (y["D"] - y["C"]) - (y["B"] - y["A"])
        close(interaction, finite(f, "interaction_ns_per_row"), "factorial interaction")
        close(y["B"] - y["A"], finite(f, "blocking_minus_spin_R32_ns_per_row"), "R32 difference")
        close(y["D"] - y["C"], finite(f, "blocking_minus_spin_selected_R_ns_per_row"), "selected-R difference")
        paired_points.append(dict(rows=rows, width=width, seed=key[2], backend=key[3],
                                  interaction_ns_per_row=interaction, **ratios))
    return plan, summary, arm_points, paired_points, payloads


def render(source, destination):
    plan, summary, arm_points, paired_points, payloads = load_inputs(source)
    synthetic = summary.get("synthetic_fixture") is True
    if synthetic and destination.is_relative_to(ROOT):
        raise ValueError("Synthetic layout fixtures require an output directory outside the repository")
    with tempfile.TemporaryDirectory(prefix="h100-factorial-plot-cache-") as cache:
        previous = {name: os.environ.get(name) for name in ("MPLCONFIGDIR", "XDG_CACHE_HOME")}
        os.environ["MPLCONFIGDIR"] = str(Path(cache) / "matplotlib")
        os.environ["XDG_CACHE_HOME"] = str(Path(cache) / "xdg")
        try:
            return draw(plan, summary, arm_points, paired_points, payloads, source, destination)
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


def draw(plan, summary, arm_points, paired_points, payloads, source, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter

    seeds = plan["timing_seeds"]
    rows, width = plan["shapes"][0]
    selected = plan["selection"]["selected_replays"][f"r{rows}-w{width}"]
    synthetic = summary.get("synthetic_fixture") is True
    caption = ("SYNTHETIC CPU-ONLY LAYOUT QA. " if synthetic else "") + CAPTION
    style = {"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
             "axes.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False,
             "axes.edgecolor": "#777777", "text.color": "#202020", "axes.labelcolor": "#303030",
             "xtick.color": "#444444", "ytick.color": "#444444", "svg.hashsalt": NAME}
    with plt.rc_context(style):
        fig, axes_grid = plt.subplots(2, 2, figsize=(13.2, 10.0))
        axes = axes_grid.ravel()
        conditions = [(arm, backend) for arm in ARMS for backend in BACKENDS]
        for index, (arm, backend) in enumerate(conditions):
            points = [p for p in arm_points if p["arm"] == arm and p["backend"] == backend]
            axes[0].scatter([seeds.index(p["seed"]) + (index - 3.5) * .075 for p in points],
                            [p["cpu_ns_per_row"] for p in points], s=44, marker=MARKERS[backend],
                            facecolors=COLORS[arm] if backend == "split" else "white",
                            edgecolors=COLORS[arm], linewidths=1.3, zorder=3)
        for backend_index, backend in enumerate(BACKENDS):
            points = [p for p in paired_points if p["backend"] == backend]
            x = [seeds.index(p["seed"]) + (backend_index - .5) * .13 for p in points]
            for axis, field in ((axes[1], "cpu_per_row_ratio"), (axes[3], "interaction_ns_per_row")):
                axis.scatter(x, [p[field] for p in points], s=48, marker=MARKERS[backend],
                             facecolors="#404040" if backend == "split" else "white",
                             edgecolors="#404040", linewidths=1.3, zorder=3)
            for metric_index, (field, (_, color)) in enumerate(METRICS.items()):
                x_rate = [seeds.index(p["seed"]) + (metric_index * 2 + backend_index - 1.5) * .075 for p in points]
                axes[2].scatter(x_rate, [p[field] for p in points], s=48, marker=MARKERS[backend],
                                facecolors=color if backend == "split" else "white", edgecolors=color,
                                linewidths=1.3, zorder=3)
        absolute_cpu = [p["cpu_ns_per_row"] for p in arm_points]
        absolute_log = min(absolute_cpu) > 0 and max(absolute_cpu) / min(absolute_cpu) >= 10
        if absolute_log:
            axes[0].set_yscale("log")
            axes[0].set_ylim(min(absolute_cpu) * .65, max(absolute_cpu) * 1.5)
        else:
            axes[0].set_ylim(0, max(max(absolute_cpu) * 1.2, 1e-6))
        cpu_ratios = [p["cpu_per_row_ratio"] for p in paired_points]
        ratio_log = min(cpu_ratios) > 0 and (min(cpu_ratios) < .1 or max(cpu_ratios) / min(cpu_ratios) >= 10)
        if ratio_log:
            axes[1].set_yscale("log")
            axes[1].set_ylim(min(min(cpu_ratios) * .65, .4), max(max(cpu_ratios) * 1.35, .65))
        else:
            axes[1].set_ylim(0, max(max(cpu_ratios) * 1.2, .65))
        for axis, logarithmic in ((axes[0], absolute_log), (axes[1], ratio_log)):
            if logarithmic:
                axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
                axis.yaxis.set_minor_formatter(NullFormatter())
            else:
                axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
        rate_values = [p[field] for p in paired_points for field in METRICS]
        lower, upper = min(min(rate_values), .99), max(max(rate_values), 1.)
        margin = max((upper - lower) * .18, .002)
        axes[2].set_ylim(lower - margin, upper + margin)
        axes[2].yaxis.set_major_locator(MaxNLocator(nbins=6))
        interaction = [p["interaction_ns_per_row"] for p in paired_points]
        lower, upper = min(min(interaction), 0.), max(max(interaction), 0.)
        margin = max((upper - lower) * .2, .05)
        axes[3].set_ylim(lower - margin, upper + margin)
        axes[3].yaxis.set_major_locator(MaxNLocator(nbins=6))
        axes[1].axhline(.50, color="#505050", linestyle="--", linewidth=1.2, zorder=2)
        axes[2].axhline(.99, color="#505050", linestyle="--", linewidth=1.2, zorder=2)
        axes[2].axhline(1., color="#aaaaaa", linestyle=":", linewidth=1, zorder=1)
        axes[3].axhline(0., color="#777777", linestyle=":", linewidth=1, zorder=1)
        for axis in axes:
            axis.set_xlim(-.48, len(seeds) - .52)
            axis.set_xticks(range(len(seeds)), [str(seed) for seed in seeds])
            axis.set_xlabel("Matched input seed")
            axis.grid(axis="y", which="major", color="#e5e5e5", linewidth=.7, zorder=0)
        axes[0].set_title("(a) All four arms · 32 observations", pad=10)
        axes[0].set_ylabel("Whole-window thread CPU (ns / normalized row)" + ("\nLog scale" if absolute_log else ""))
        axes[1].set_title("(b) Primary D/A CPU · chosen ceiling 0.50", pad=10)
        axes[1].set_ylabel("Whole-window CPU / row, D / A" + ("\nLog scale" if ratio_log else ""))
        axes[2].set_title("(c) Primary D/A throughput · chosen floor 0.99", pad=10)
        axes[2].set_ylabel("Median period throughput, D / A")
        axes[2].legend(handles=[Line2D([], [], marker="o", linestyle="none", color=color, label=label)
                                for label, color in METRICS.values()], loc="best", frameon=True,
                       facecolor="white", framealpha=.92, fontsize=9)
        axes[3].set_title("(d) Prespecified interaction · descriptive zero", pad=10)
        axes[3].set_ylabel("(Y_D − Y_C) − (Y_B − Y_A)\nThread CPU ns / normalized row")
        title = "Native-window wait policy × replay grouping"
        fig.suptitle(("SYNTHETIC LAYOUT QA · " if synthetic else "") + title, fontsize=15, y=.985)
        fig.text(.5, .95, f"One H100 · {rows:,} rows × {width:,} BF16 features · four matched seeds · native burst in every arm",
                 ha="center", fontsize=10, color="#555555")
        labels = {"A": "A · R32 spin", "B": "B · R32 blocking",
                  "C": f"C · R{selected} spin", "D": f"D · R{selected} blocking"}
        fig.legend(handles=[Line2D([], [], marker="s", linestyle="none", color=COLORS[arm],
                                   label=labels[arm], markersize=7) for arm in ARMS],
                   loc="upper center", bbox_to_anchor=(.5, .93), ncol=4, frameon=False, fontsize=10)
        fig.legend(handles=[Line2D([], [], marker=MARKERS[backend], linestyle="none", color="#404040",
                                   markerfacecolor="#404040" if backend == "split" else "white",
                                   label=backend, markersize=7) for backend in BACKENDS],
                   loc="lower center", bbox_to_anchor=(.5, .037), ncol=2, frameon=False, fontsize=10)
        fig.text(.5, .026, "CPU includes the native collector loop. Setup, cgroup reads and outer metadata are outside the inner scope.",
                 ha="center", fontsize=9, color="#555555")
        fig.text(.5, .009, "All points shown · horizontal offsets separate conditions · one device/session · no confidence intervals",
                 ha="center", fontsize=9, color="#555555")
        fig.subplots_adjust(left=.085, right=.98, top=.84, bottom=.12, hspace=.4, wspace=.28)
        destination.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".render-", dir=destination) as temporary:
            stage = Path(temporary)
            png, svg = stage / (NAME + ".png"), stage / (NAME + ".svg")
            fig.savefig(png, dpi=220, facecolor="white", metadata={"Description": caption})
            fig.savefig(svg, facecolor="white", metadata={"Date": None, "Title": title, "Description": caption})
            plt.close(fig)
            script = Path(__file__).resolve()
            payloads[script] = script.read_bytes()
            relative = lambda path: str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
            metadata = dict(
                caption=caption, synthetic_fixture=synthetic,
                generated_utc=datetime.now(timezone.utc).isoformat(),
                input_sha256={relative(path): sha(data) for path, data in sorted(payloads.items())},
                output_sha256={path.name: sha(path.read_bytes()) for path in (png, svg)},
                campaign_revision=summary["campaign_revision"], selected_replays=selected,
                python_version=platform.python_version(), matplotlib_version=matplotlib.__version__, png_dpi=220,
                cpu_scope="historical_collect_window invocation, including native loop bookkeeping",
                excluded_from_primary_cpu=["setup", "cgroup reads", "outer diagnostic metadata"],
                per_burst_cpu_collected=False, confidence_intervals=False, devices_observed=1,
                matched_input_seeds=4, independent_device_sample_claim=False,
                cpu_axis_scale="log" if absolute_log else "linear",
                cpu_ratio_axis_scale="log" if ratio_log else "linear",
                log_scale_reason={
                    "absolute_cpu": "Positive values span at least an order of magnitude" if absolute_log else "Linear scale; no log trigger",
                    "primary_cpu_ratio": "A ratio is below 0.1 or positive ratios span at least an order of magnitude" if ratio_log else "Linear scale; no log trigger",
                },
                point_counts=dict(absolute_cpu=len(arm_points), primary_cpu=len(paired_points),
                                  primary_rates=2 * len(paired_points), interaction=len(paired_points)),
                chosen_cpu_ratio_ceiling=.50, chosen_wall_rate_ratio_floor=.99, chosen_cuda_rate_ratio_floor=.99,
                interaction_zero_is_acceptance_threshold=False,
                arm_points=arm_points, matched_points=paired_points,
            )
            sidecar = stage / (NAME + ".json")
            sidecar.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            checksums = {os.path.relpath(path, destination): sha(data) for path, data in payloads.items()}
            checksums.update({path.name: sha(path.read_bytes()) for path in (png, svg, sidecar)})
            inventory = stage / "SHA256SUMS"
            inventory.write_text("".join(digest + "  " + name + "\n" for name, digest in sorted(checksums.items())), encoding="utf-8")
            for artifact in (png, svg, sidecar, inventory):
                os.replace(artifact, destination / artifact.name)
    print("Saved factorial PNG, SVG, provenance JSON and separate SHA inventory for all 32 arm observations")
    return destination / (NAME + ".png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DESTINATION)
    options = parser.parse_args()
    render(options.input_dir.resolve(), options.output_dir.resolve())
