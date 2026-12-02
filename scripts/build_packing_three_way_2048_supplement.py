#!/usr/bin/env python3
"""Build a concise PDF supplement from the published 2048-row cohort outputs."""
from datetime import datetime
import hashlib
from pathlib import Path
import json
import statistics

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import BaseDocTemplate, Frame, PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/packing-three-way-2048"
OUTPUT = ROOT / "output/pdf/H100_20261203_2048row_three_way_supplement.pdf"
FONT = Path.home() / "Library/Fonts/NotoSansKR-Regular.ttf"

NAVY = colors.HexColor("#15304B")
TEAL = colors.HexColor("#087E83")
INK = colors.HexColor("#243540")
MUTED = colors.HexColor("#657782")
PALE = colors.HexColor("#EEF5F6")
GRID = colors.HexColor("#D7E1E5")
GOLD = colors.HexColor("#FFF4DE")
WHITE = colors.white


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pct(ratio):
    return "%+.2f%%" % ((ratio - 1) * 100)


def median_ratio(summary, pool, backend, clock):
    values = [entry["ratios"][backend][clock]
              for entry in summary["periods_by_pool"][str(pool)]["per_seed"].values()]
    return statistics.median(values)


def make_styles():
    if not FONT.is_file():
        raise SystemExit("Korean-capable Noto Sans font not found: " + str(FONT))
    pdfmetrics.registerFont(TTFont("NotoKR", str(FONT)))
    base = getSampleStyleSheet()
    return {
        "eyebrow": ParagraphStyle("eyebrow", parent=base["Normal"], fontName="NotoKR",
                                  fontSize=8, leading=11, textColor=TEAL, spaceAfter=5),
        "title": ParagraphStyle("title", parent=base["Title"], fontName="NotoKR",
                                fontSize=24, leading=31, textColor=NAVY, alignment=TA_CENTER,
                                spaceAfter=7),
        "subtitle": ParagraphStyle("subtitle", parent=base["Normal"], fontName="NotoKR",
                                   fontSize=9, leading=14, textColor=MUTED, alignment=TA_CENTER,
                                   spaceAfter=13),
        "h1": ParagraphStyle("h1", parent=base["Heading1"], fontName="NotoKR",
                             fontSize=16, leading=21, textColor=NAVY, spaceBefore=3, spaceAfter=8),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontName="NotoKR",
                             fontSize=10, leading=14, textColor=TEAL, spaceBefore=7, spaceAfter=4),
        "body": ParagraphStyle("body", parent=base["BodyText"], fontName="NotoKR",
                               fontSize=8.4, leading=13, textColor=INK, spaceAfter=6,
                               wordWrap="CJK"),
        "small": ParagraphStyle("small", parent=base["BodyText"], fontName="NotoKR",
                                fontSize=7.2, leading=10.2, textColor=MUTED, spaceAfter=4,
                                wordWrap="CJK"),
        "cell": ParagraphStyle("cell", parent=base["BodyText"], fontName="NotoKR",
                               fontSize=7.1, leading=9.5, textColor=INK, wordWrap="CJK"),
        "cell_white": ParagraphStyle("cell_white", parent=base["BodyText"], fontName="NotoKR",
                                      fontSize=7.1, leading=9.5, textColor=WHITE, wordWrap="CJK"),
        "metric": ParagraphStyle("metric", parent=base["BodyText"], fontName="NotoKR",
                                  fontSize=17, leading=20, textColor=TEAL, alignment=TA_CENTER),
        "metric_label": ParagraphStyle("metric_label", parent=base["BodyText"], fontName="NotoKR",
                                        fontSize=7, leading=9, textColor=MUTED, alignment=TA_CENTER),
    }


def paragraph(text, style):
    return Paragraph(text, style)


def table(headers, rows, widths, styles, font_size=7.1):
    data = [[paragraph(str(value), styles["cell_white"]) for value in headers]]
    data.extend([[paragraph(str(value), styles["cell"]) for value in row] for row in rows])
    result = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TEAL),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, PALE]),
        ("GRID", (0, 0), (-1, -1), 0.35, GRID),
    ]))
    return result


def resource_cards(resource, styles, width):
    values = [
        ("18 / 18", "units accepted"),
        ("108 / 108", "periods reconstructed"),
        ("3,312 / 3,312", "valid sensor reads"),
        ("29 / 108", "full-window telemetry periods"),
    ]
    cards = []
    card_width = width / len(values)
    for value, label in values:
        inner = Table([[paragraph(value, styles["metric"])],
                       [paragraph(label, styles["metric_label"])]],
                      colWidths=[card_width - 12])
        inner.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), PALE),
            ("BOX", (0, 0), (-1, -1), 0.5, GRID),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ]))
        cards.append(inner)
    return Table([cards], colWidths=[card_width] * len(cards), hAlign="LEFT",
                 style=TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")] ))


def page_chrome(canvas, document):
    canvas.saveState()
    width, height = A4
    canvas.setStrokeColor(GRID)
    canvas.setLineWidth(0.5)
    canvas.line(16 * mm, height - 12 * mm, width - 16 * mm, height - 12 * mm)
    canvas.setFont("NotoKR", 7)
    canvas.setFillColor(MUTED)
    canvas.drawString(16 * mm, height - 9.5 * mm, "H100 RMSNorm Lab | 2048-row three-way supplement")
    canvas.line(16 * mm, 12 * mm, width - 16 * mm, 12 * mm)
    canvas.drawString(16 * mm, 8 * mm, "Descriptive measurements | 2026-12-03")
    canvas.drawRightString(width - 16 * mm, 8 * mm, "Page %d" % document.page)
    canvas.restoreState()


def main():
    summary = read_json(RESULTS / "summary.json")
    if (summary.get("dataset_state") != "complete"
            or summary.get("successful_timing_units") != 18
            or summary.get("observed_admitted_periods") != 108):
        raise ValueError("The PDF requires the complete registered 18-unit cohort")

    resource = summary["gpu_resource_usage"]
    pool_rows = []
    for pool in (1, 64, 1152):
        two_wall = median_ratio(summary, pool, "two_physical", "wall")
        two_cuda = median_ratio(summary, pool, "two_physical", "cuda")
        cpp_wall = median_ratio(summary, pool, "qualified_cpp", "wall")
        cpp_cuda = median_ratio(summary, pool, "qualified_cpp", "cuda")
        decisions = summary["periods_by_pool"][str(pool)]["decisions"]
        pool_rows.append([
            str(pool), pct(two_wall), pct(two_cuda), pct(cpp_wall), pct(cpp_cuda),
            "Below 5%" if not decisions["four_vs_two_performance_component"] else "Pass",
            "Below 5%" if not decisions["four_vs_cpp_performance_component"] else "Pass",
        ])

    records = sorted((RESULTS / "timing/records").glob("timing-*.json"))
    start_times, end_times = [], []
    for path in records:
        record = read_json(path)
        start_times.append(datetime.fromisoformat(record["started_utc"]))
        end_times.append(datetime.fromisoformat(record["finished_utc"]))
    start_utc, end_utc = min(start_times), max(end_times)
    run_minutes = (end_utc - start_utc).total_seconds() / 60

    styles = make_styles()
    width = A4[0] - 32 * mm
    doc = BaseDocTemplate(str(OUTPUT), pagesize=A4, rightMargin=16 * mm, leftMargin=16 * mm,
                          topMargin=18 * mm, bottomMargin=17 * mm,
                          title="H100 2048-row RMSNorm Three-way Comparison",
                          author="H100 RMSNorm Lab")
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="body",
                  leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates([PageTemplate(id="all-pages", frames=[frame], onPage=page_chrome)])
    story = []

    story.extend([
        Spacer(1, 8 * mm),
        paragraph("H100 RMSNORM LAB | COHORT SUPPLEMENT", styles["eyebrow"]),
        paragraph("2048-row three-way comparison", styles["title"]),
        paragraph("Same-output comparison of the qualified C++ operator and the original 4- and 2-physical-warp Triton implementations", styles["subtitle"]),
        resource_cards(resource, styles, width),
        Spacer(1, 9 * mm),
        paragraph("Executive result", styles["h1"]),
        paragraph("All 18 registered units and 108 timing periods completed with closed supervisors. Exact output, residual, tail, sentinel and free-memory headroom checks passed. Neither the four-vs-two nor the four-vs-C++ performance component reached the preregistered 5% threshold in any pool.", styles["body"]),
        paragraph("Pool-level matched throughput ratios", styles["h2"]),
        paragraph("Values are six-input medians. Positive percentages favor four physical warps. A component passes only if every one of the six matched inputs reaches at least 5% on both wall and CUDA-event clocks.", styles["small"]),
        table(["Pool", "4 vs 2 wall", "4 vs 2 CUDA", "4 vs C++ wall", "4 vs C++ CUDA", "4 vs 2", "4 vs C++"],
              pool_rows, [width * x for x in (.07, .12, .12, .13, .13, .20, .20)], styles),
        paragraph("Interpretation: the 4-vs-2 wall/CUDA medians range from +3.56% to +4.17%, below the registered bar. Four-vs-C++ wall/CUDA medians are +0.87%/+0.88% at pool 1, -1.05%/-1.05% at pool 64 and -1.18%/-1.19% at pool 1152. These results do not establish equivalence, a universal dispatch threshold, or a definitive winner.", styles["body"]),
        PageBreak(),
        paragraph("Study design and verification", styles["h1"]),
        table(["Item", "Registered / observed value"], [
            ["Workload", "BF16 fused residual-add and RMSNorm; width 4096; 2048 active rows; pools 1, 64 and 1152."],
            ["Cohort", "Six fresh seeds (8601-8606) x three pools = 18 matched units and 108 periods; two technical periods per backend in each unit."],
            ["Timing", "79 graph replay bursts per period, frozen from the positive seed-8600 calibration pilot; each unit is run sequentially under the shared GPU lock."],
            ["Storage", "72 GiB persistent output storage plus 36 MiB of guard rows; minimum period-boundary free memory was %.2f GiB." % (resource["minimum_observed_free_bytes"] / (1 << 30))],
            ["Correctness", "All accepted records pass full-output, residual, tail-preservation, sentinel and graph/source identity checks."],
            ["Evidence", "Each unit retains the closed record, transport receipt/archive, coordinator logs and compiled PTX/cubin artifacts."],
        ], [width * .22, width * .78], styles),
        paragraph("H100 resource observations", styles["h2"]),
        table(["Metric", "Observed value", "Scope"], [
            ["GPU utilization", "Median %.1f%%; sampled maximum %.1f%%" % (resource["utilization_percent"]["median"], resource["utilization_percent"]["maximum"]), "3,312 one-second in-period NVML reads"],
            ["Device memory", "Median / sampled peak %.3f GiB" % (resource["memory_used_bytes"]["median"] / (1 << 30)), "Maximum observed HBM allocation sample"],
            ["Power", "Median %.3f W; sampled maximum %.3f W" % (resource["power_watts"]["median"], resource["power_watts"]["maximum"]), "Device power snapshots, not energy"],
            ["Temperature", "Median %.1f C; sampled maximum %.1f C" % (resource["temperature_c"]["median"], resource["temperature_c"]["maximum"]), "Sensor samples during measured periods"],
            ["SM clock", "Median %.0f MHz; sampled maximum %.0f MHz" % (resource["sm_clock_mhz"]["median"], resource["sm_clock_mhz"]["maximum"]), "Observed clock readings; clocks were not managed"],
            ["Campaign span", "%.1f minutes" % run_minutes, "%s to %s UTC" % (start_utc.strftime("%H:%M:%S"), end_utc.strftime("%H:%M:%S"))],
        ], [width * .20, width * .38, width * .42], styles),
        PageBreak(),
        paragraph("Telemetry coverage and limits", styles["h1"]),
        paragraph("All 3,312 individual NVML readings are valid. However, only %d of %d periods satisfy the registered full-window edge/gap rule. The full-memory composite is therefore ineligible for all three pools. Missing window coverage is kept explicit; valid sensor reads alone do not imply complete period coverage." % (resource["telemetry_complete_periods"], resource["telemetry_periods"]), styles["body"]),
        paragraph("This is a descriptive six-input study on one H100 and one pinned software/build stack. Repeated periods are technical repeats, not independent samples. No population confidence intervals, energy claim, hardware-counter mechanism, serving-default recommendation or universal row threshold is established.", styles["body"]),
        paragraph("Reproduction and artifact map", styles["h2"]),
        table(["Repository artifact", "Contents"], [
            ["results/packing-three-way-2048/REPORT.md", "Reconstructed pool decisions and resource coverage."],
            ["results/packing-three-way-2048/summary.json", "Canonical summary, record hashes and resource statistics."],
            ["results/packing-three-way-2048/periods.csv", "All 108 period-level measurements and coverage flags."],
            ["results/packing-three-way-2048/nvml_samples.csv", "All 3,312 timestamped sensor reads and per-period coverage labels."],
            ["results/packing-three-way-2048/timing/records/", "Closed raw unit records and compiled artifacts."],
            ["experiments/packing-three-way-2048/PLAN.md", "Registered design, ordering, limits and stopping rules."],
        ], [width * .48, width * .52], styles),
        Spacer(1, 4 * mm),
        paragraph("Integrity", styles["h2"]),
        paragraph("Timing pin SHA256: %s<br/>Analysis summary SHA256: %s<br/>Campaign identity: %s" % (
            summary["timing_pin_sha256"], hashlib.sha256((RESULTS / "summary.json").read_bytes()).hexdigest(),
            summary["study_id"]), styles["small"]),
        paragraph("The PDF is a concise companion to the machine-readable records. The CSV and raw JSON files preserve the full period and sensor series.", styles["small"]),
    ])

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.build(story)
    print(json.dumps({"output": str(OUTPUT), "units": summary["successful_timing_units"],
                      "periods": summary["observed_admitted_periods"], "nvml_samples": resource["total_samples"],
                      "telemetry_complete_periods": resource["telemetry_complete_periods"],
                      "campaign_span_minutes": round(run_minutes, 1)}, indent=2))


if __name__ == "__main__":
    main()
