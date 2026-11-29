"""Append the batch-size extension to the previously published Korean portfolio."""

import argparse
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments/projection-paired"))
import session_pdf as layout

plt, PdfPages = layout.plt, layout.PdfPages
INK, TEAL, MUTED, RULE = layout.INK, layout.TEAL, layout.MUTED, layout.RULE
GOLD = "#9a6533"
R = ROOT / "results/vram-scaling"
URL = "https://github.com/hyscodebase/h100-rmsnorm-lab/blob/codex/h100-vram-scaling-20261129/results/vram-scaling/"


def txt(fig, x, y, s, size=10, color=INK, **kwargs):
    return fig.text(x, y, s, fontsize=size, color=color, **kwargs)


def link(fig, x, y, title, file):
    txt(fig, x, y, title, 9, TEAL, url=URL + file)


def axes(fig, rect):
    ax = fig.add_axes(rect)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color(RULE)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=RULE, lw=0.6)
    ax.set_axisbelow(True)
    return ax


def capacity(pdf, n, high, groups):
    f = layout.page(
        "배치가 커지면 VRAM을 얼마나 쓰나",
        "입력·출력 버퍼와 네 출력의 검증용 복사본을 유지한 BF16 투영 체인",
        n,
    )
    keys = sorted(groups)
    pos = list(range(len(keys)))
    active = [float(groups[k][0]["input_output_gib"]) for k in keys]
    ref = [float(groups[k][0]["correctness_reference_gib"]) for k in keys]
    device = [median(float(v["peak_period_vram_gib"]) for v in groups[k]) for k in keys]
    ax = axes(f, [0.12, 0.505, 0.78, 0.255])
    ax.bar(pos, active, width=0.52, color=TEAL, label="입력·출력·가중치")
    ax.bar(pos, ref, width=0.52, bottom=active, color="#b2d9d5", label="검증용 복사본")
    ax.scatter(pos, device, color=GOLD, marker="D", s=27, label="NVML 구간 최고값의 중앙값", zorder=4)
    ax.set_xticks(pos, [f"{w:,}\n{rows:,}행" for w, rows in keys], fontsize=8)
    ax.set_ylabel("GiB")
    ax.set_ylim(0, max([80] + device) * 1.03)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.04, 1.01), ncol=3, fontsize=7, frameon=False)
    txt(f, 0.077, 0.430, "큰 배치의 실측 점유율", 16)
    rows = []
    for w, h in sorted(high.items()):
        rr = groups.get((w, h), [])
        if rr:
            rows.append(
                (
                    f"{w:,}",
                    f"{h:,}",
                    len(rr),
                    f"{median(float(v['median_period_vram_pct']) for v in rr):.2f}%",
                    f"{max(float(v['peak_period_vram_gib']) for v in rr):.2f}",
                )
            )
    layout.grid(
        f,
        0.379,
        ["출력 폭", "높은 부하 행 수", "시드 수", "구간 점유율¹", "최고 GiB"],
        [0.15, 0.325, 0.51, 0.69, 0.852],
        rows,
        step=0.039,
    )
    txt(
        f,
        0.077,
        0.222,
        "512행과 1,536행에서 수치 검증을 수행한 뒤, NVML 피크로 장치 메모리 90%에 가까운 행 수를 골랐습니다.\n"
        "두 출력 폭은 출력 배열 크기가 달라 각각 독립적으로 보정했습니다.",
        9,
        MUTED,
        linespacing=1.6,
    )
    txt(
        f,
        0.077,
        0.145,
        "¹ 시드마다 처리량 측정 구간의 VRAM 점유율 중앙값을 구한 뒤 다시 중앙값을 냈습니다.\n"
        "장치 전체 점유량에는 검증 자료, 프레임워크 예약 메모리와 CUDA 작업 공간이 포함됩니다.",
        9,
        MUTED,
        linespacing=1.6,
    )
    link(f, 0.077, 0.091, "행 수·버퍼 크기·점유율 CSV", "units.csv")
    link(f, 0.47, 0.091, "원본 장치 표본 CSV", "device-samples.csv")
    pdf.savefig(f)
    plt.close(f)


def effect(pdf, n, summary, groups):
    f = layout.page(
        "큰 배치에서도 융합이 유리한가",
        "동일한 행 수·출력 폭·시드에서 분리 구현과 융합 구현을 두 순서로 측정",
        n,
    )
    ax = axes(f, [0.15, 0.505, 0.72, 0.26])
    for w, marker, color in [(4096, "o", TEAL), (12288, "s", GOLD)]:
        cells = sorted((rows, vals) for (width, rows), vals in groups.items() if width == w)
        for rows, vals in cells:
            ax.scatter(
                [rows] * len(vals), [float(x["gain_pct"]) for x in vals], color=color, alpha=0.3, s=14
            )
        if cells:
            ax.plot(
                [x for x, _ in cells],
                [median(float(v["gain_pct"]) for v in vals) for _, vals in cells],
                marker=marker,
                color=color,
                lw=1.7,
                label=f"출력 폭 {w:,}",
            )
    ax.axhline(0, color=MUTED, lw=0.7)
    ax.axhline(1, color=MUTED, ls=":", lw=0.75)
    ax.set_xlabel("입력 행 수")
    ax.set_ylabel("융합 이득 (%)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.015), ncol=2, frameon=False, fontsize=8)
    txt(f, 0.077, 0.426, "동일 시드의 큰 배치와 512행 비교", 16)
    rows = []
    for w in (4096, 12288):
        c = [r for r in summary["width_contrasts"] if r["width"] == w]
        if c:
            dif = [x["high_minus_low_pp"] for x in c]
            rows.append(
                (
                    f"{w:,}",
                    len(c),
                    f"{median(dif):+.3f}",
                    f"{median(x['fused_rows_s_change_pct'] for x in c):+.2f}%",
                    f"{median(x['split_rows_s_change_pct'] for x in c):+.2f}%",
                )
            )
    layout.grid(
        f,
        0.373,
        ["출력 폭", "대응 시드", "이득 변화 (%p)", "융합 처리량 변화", "분리 처리량 변화"],
        [0.134, 0.299, 0.469, 0.675, 0.862],
        rows,
        step=0.045,
    )
    txt(
        f,
        0.077,
        0.202,
        "옅은 점은 개별 시드, 선은 행 수별 중앙값, 가로 점선은 융합 이득 1%입니다. 표는 동일 시드에서 512행과\n"
        "큰 배치를 비교한 중앙값입니다. 마지막 두 열은 각 구현이 초당 처리한 행 수의 변화율입니다.",
        9,
        MUTED,
        linespacing=1.6,
    )
    txt(
        f,
        0.077,
        0.128,
        "측정 대상은 단일 H100의 합성 투영 체인입니다. 각 조건에서 워밍업 후 24초 이상인 구간을 네 번 기록했습니다.",
        9,
        INK,
    )
    link(f, 0.077, 0.091, "시드별 대응 차이 CSV", "contrasts.csv")
    link(f, 0.47, 0.091, "백엔드별 구간 CSV", "periods.csv")
    pdf.savefig(f)
    plt.close(f)


def hours(pdf, n, s, units):
    f = layout.page(
        "두 시간의 측정과 10번째 시드", "2026년 11월 29일 한국시간 19시 37분부터 21시 37분까지", n
    )
    x = s["resources"]
    for xx, val, lab in [
        (0.075, f"{x['benchmark_wall_min']:.1f}분", "원격 체크포인트 실행"),
        (0.375, f"{x['cuda_min']:.1f}분", "처리량 구간 CUDA 이벤트"),
        (0.687, f"{x['in_period_samples']:,}건", "처리량 구간 NVML 표본"),
    ]:
        txt(f, xx, 0.735, val, 25, TEAL)
        txt(f, xx, 0.70, lab, 9, MUTED)
    hs = []
    for label, h in zip(("19:37–20:37", "20:37–21:37"), s["hours"]):

        def opt(k, dig):
            return "·" if h[k] is None else f"{h[k]:.{dig}f}"

        hs.append(
            (
                label,
                opt("benchmark_wall_min", 1),
                opt("cuda_min", 1),
                f"{h['in_period_samples']:,}",
                opt("median_gpu_busy_pct", 0),
                opt("median_power_w", 1),
                "·" if h["peak_vram_mib"] is None else f"{h['peak_vram_mib'] / 1024:.2f}",
            )
        )
    layout.grid(
        f,
        0.625,
        ["시간", "원격 분", "CUDA 분", "표본 수", "busy (%)", "중앙 W", "최고 GiB"],
        [0.146, 0.304, 0.421, 0.541, 0.653, 0.759, 0.861],
        hs,
        step=0.044,
        font=9,
    )
    txt(f, 0.077, 0.441, "기존 폭 비교를 10개 시드로 갱신", 16)
    txt(f, 0.077, 0.376, f"{s['updated_primary_pp']:+.3f}%p", 24, TEAL)
    txt(
        f,
        0.077,
        0.340,
        f"폭 4,096과 12,288 사이 융합 이득 차이의 중앙값 · 양수인 완결 시드 {s['updated_positive']}/{s['updated_n']}개",
        10,
    )
    txt(
        f,
        0.077,
        0.253,
        f"앞선 5시간 창의 9개 시드에서는 {s['old_primary_pp']:+.3f}%p였습니다. 이번에는 시드 4210의 남은 세 폭을\n"
        "기존 소스·입력·커널과 동일한 48초 프로토콜로 측정해 여섯 폭을 완성했습니다.",
        9,
        MUTED,
        linespacing=1.6,
    )
    txt(
        f,
        0.077,
        0.153,
        f"두 시간 동안 종료 기록 {len(units)}건을 검증했습니다. CUDA 시간은 동시에 동작한 8개 스트림을 한 번만 셉니다.\n"
        "표의 GPU busy와 전력 중앙값은 처리량 측정 구간의 장치 표본에서 계산했습니다.",
        9,
        MUTED,
        linespacing=1.6,
    )
    link(f, 0.077, 0.093, "두 시간의 전체 실험 기록", "REPORT.md")
    link(f, 0.467, 0.093, "원자료와 재검증 코드", "session-data.zip")
    pdf.savefig(f)
    plt.close(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--font", type=Path)
    ap.add_argument("--output", type=Path, default=ROOT / layout.PDF)
    args = ap.parse_args()
    if args.font:
        layout.font_manager.fontManager.addfont(args.font)
        font = layout.font_manager.FontProperties(fname=args.font).get_name()
    else:
        layout.font_manager.findfont("Noto Sans KR", fallback_to_default=False)
        font = "Noto Sans KR"
    plt.rcParams.update(
        {"font.family": font, "font.size": 9, "pdf.fonttype": 42, "axes.unicode_minus": False}
    )
    pin = json.loads((R / "source-pin.json").read_bytes())
    old = layout.PdfReader(
        BytesIO(
            subprocess.check_output(
                ["git", "show", f"{pin['prior_publication']}:{layout.PDF.as_posix()}"], cwd=ROOT
            )
        )
    )
    n = len(old.pages)
    s = json.loads((R / "summary.json").read_bytes())
    high = {int(k): v for k, v in s["high_shapes"].items()}
    units = layout.read_table(R / "units.csv")
    groups = defaultdict(list)
    for u in units:
        if u["kind"] == "scaling" and u["status"] == "measured":
            groups[int(u["width"]), int(u["rows"])].append(u)
    if not groups or not high:
        raise ValueError("At least one accepted timing and high-shape calibration are required.")
    new = BytesIO()
    with PdfPages(new) as pdf:
        capacity(pdf, n + 1, high, groups)
        effect(pdf, n + 2, s, groups)
        hours(pdf, n + 3, s, units)
    out = layout.PdfWriter()
    out.append(old)
    out.append(layout.PdfReader(new))
    for i, title in enumerate(
        ("큰 배치의 VRAM 점유율", "배치 크기와 융합 이득", "두 시간 사용량과 보완 측정")
    ):
        out.add_outline_item(title, n + i)
    out.open_destination = out.pages[n]
    out.add_metadata(
        {"/Title": "H100 RMSNorm 연구 누적 기록", "/Subject": "배치 크기·VRAM 점유율·융합 처리량"}
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as f:
        out.write(f)
    print(f"{len(out.pages)} pages including {n} prior pages")


if __name__ == "__main__":
    main()
