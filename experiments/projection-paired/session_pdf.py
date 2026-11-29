"""Append the paired projection data and device-hour results to the audited Korean portfolio PDF."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
from io import BytesIO
import json
from pathlib import Path
from statistics import median
import subprocess

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from pypdf import PdfReader, PdfWriter


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/projection-paired"
PDF = Path("output/pdf/H100_RMSNorm_연구누적기록.pdf")
KST = timezone(timedelta(hours=9))
INK, TEAL, MUTED, RULE = "#142e40", "#007a70", "#4e6472", "#d1dce0"
WIDTHS = (4096, 5120, 6144, 8192, 11008, 12288)
URL = "https://github.com/hyscodebase/h100-rmsnorm-lab/blob/codex/h100-projection-paired-20261129/results/projection-paired/"


def read_table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def page(title, subtitle, number):
    f = plt.figure(figsize=(8.2677, 11.6929))
    f.text(.075, .946, "H100 RMSNorm   /   2026.11.29", color=TEAL, fontsize=10)
    f.text(.075, .888, title, color=INK, fontsize=24)
    f.text(.077, .848, subtitle, color=MUTED, fontsize=10)
    f.add_artist(Line2D([.075,.925],[.822,.822], transform=f.transFigure, color=RULE, lw=.8))
    f.add_artist(Line2D([.075,.925],[.061,.061], transform=f.transFigure, color=RULE, lw=.8))
    f.text(.075,.037,"hyscodebase/h100-rmsnorm-lab   ·   단일 H100 80GB HBM3", color=MUTED, fontsize=8)
    f.text(.925,.037,str(number), color=MUTED, ha="right", fontsize=8)
    return f


def grid(f, top, headers, xs, rows, step=.033, font=10):
    for x, label in zip(xs, headers):
        f.text(x, top, label, fontsize=font-1, color=MUTED, ha="center")
    for i, row in enumerate(rows, 1):
        y = top - i*step
        for x, value in zip(xs, row):
            f.text(x, y, str(value), fontsize=font, color=INK, ha="center")
        f.add_artist(Line2D([.078,.922],[y-.010,y-.010],transform=f.transFigure,color=RULE,lw=.48))
    return top - len(rows)*step


def link(f, x, y, label, path):
    f.text(x, y, label, color=TEAL, fontsize=9, url=URL+path)


def gain_page(pdf, number, summary):
    f = page("출력 폭에 따른 융합 이득", "같은 입력 시드에서 잰 residual RMSNorm 융합과 분리 구현의 투영 체인 처리량", number)
    rows = summary["rows"]
    fresh = [r for r in rows if r["kind"] == "paired"]
    by_seed = {}
    for r in fresh:
        by_seed.setdefault(r["seed"], {})[r["width"]] = r["gain_percent"]
    complete = [v for v in by_seed.values() if set(v) == set(WIDTHS)]
    ax = f.add_axes([.132, .500, .752, .273])
    for values in complete:
        ax.plot(range(len(WIDTHS)), [values[w] for w in WIDTHS], "-", color="#afc7c6", linewidth=.8, alpha=.82)
    if complete:
        ax.plot(range(len(WIDTHS)), [median(v[w] for v in complete) for w in WIDTHS],
                "o-", color=TEAL, lw=2.2, markersize=4)
    ax.axhline(1, ls=(0,(4,3)), color="#987448", lw=1)
    ax.set_xticks(range(len(WIDTHS)), [f"{w:,}" for w in WIDTHS])
    ax.set_xlim(-.15, len(WIDTHS)-.85)
    ymin = min([0] + [v for series in complete for v in series.values()])
    ymax = max([1.15] + [v for series in complete for v in series.values()])
    ax.set_ylim(ymin-.05, ymax+.15)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.set_xlabel("하류 투영의 출력 폭", color=MUTED, labelpad=6)
    ax.set_ylabel("분리 구현 대비 처리량 이득 (%)", color=MUTED, labelpad=8)
    ax.grid(axis="y", color=RULE, lw=.5)
    ax.spines[["right","top"]].set_visible(False)
    ax.spines[["bottom","left"]].set_color(RULE)
    ax.tick_params(axis="both",colors=MUTED,labelsize=8)
    f.text(.078,.424,f"옅은 선은 여섯 폭을 마친 개별 시드 {len(complete)}개, 진한 선은 폭별 중앙값입니다. 점선은 사전 등록한 1% 기준입니다.",
           fontsize=9, color=MUTED)
    f.text(.075,.366,"기존 9개 조건의 재측정",fontsize=15,color=INK)
    table = []
    for w in (4096,6144,12288):
        matched = [r for r in rows if r["kind"] == "historical" and r["width"] == w]
        if matched:
            gains = [median(r[k] for r in matched) for k in ("original_gain_percent","gain_percent","gain_change_pp")]
            table.append((f"{w:,}",len(matched),f"{gains[0]:+.3f}%",f"{gains[1]:+.3f}%",f"{gains[2]:+.3f}%p"))
    grid(f,.319,["출력 폭","대응 쌍","기존 이득","재측정 이득","쌍별 변화 중앙값"],[.14,.28,.45,.64,.832],table)
    f.text(.077,.151,"구간당 6초 이상 측정하고 기존 시드, 입력·가중치 해시, 커널 바이너리, 실행 순서와 네 출력의 비트 일치를 확인했습니다.\n"
                     "기존 실행에는 외부 GPU 수집기가 추가로 동작했습니다. 날짜 간 차이는 이 조건에서의 재현 범위를 나타냅니다.",
           fontsize=9,color=MUTED,linespacing=1.6)
    link(f,.077,.096,"절대 처리량과 쌍별 변화 CSV", "comparisons.csv")
    pdf.savefig(f)
    plt.close(f)


def seeds_page(pdf, number, summary, orders):
    f = page("시드별로 본 처리량 차이", "512행 × 4,096 BF16 입력에서 두 구현의 실행 순서를 바꿔 각각 두 번, 구간당 48초 이상 측정", number)
    by_seed = {}
    for r in summary["rows"]:
        if r["kind"] == "paired":
            by_seed.setdefault(r["seed"], {})[r["width"]] = r["gain_percent"]
    contrasts = {int(k):v for k,v in summary["complete_seed_contrasts_pp"].items()}
    value = "측정 중" if not contrasts else f"{median(contrasts.values()):+.3f}%p"
    f.text(.075,.738,value,fontsize=31,color=TEAL)
    f.text(.075,.695,f"출력 폭 4,096의 융합 이득에서 12,288의 이득을 뺀 값의 중앙값 · 완결 시드 {len(contrasts)}개",
           fontsize=10,color=INK)
    data = []
    for seed, values in sorted(by_seed.items()):
        data.append([seed,*(f"{values[w]:+.3f}" if w in values else "·" for w in WIDTHS),
                     f"{contrasts[seed]:+.3f}" if seed in contrasts else "·"])
    grid(f,.619,["시드",*[f"{w:,}" for w in WIDTHS],"차이 (%p)"],
         [.109,.211,.313,.415,.517,.619,.721,.858],data,step=.028,font=8.7)
    f.text(.077,.223,"각 폭의 숫자는 분리 구현 대비 융합 처리량의 변화율(%)입니다. 점은 저장되지 않은 조건입니다.\n"
                     "한 시드의 여섯 폭을 모두 측정하면 주 비교에 포함합니다. 블록·스트림·반복 횟수는 시드 수에 더하지 않습니다.",
           fontsize=9,color=MUTED,linespacing=1.6)
    complete = len(contrasts)
    positive = sum(v>0 for v in contrasts.values())
    passes = sum(by_seed[seed][4096] >= 1 for seed in contrasts)
    paired = [o for o in orders if o["collection"]=="paired"]
    cases = {o["case"] for o in paired}
    negative = {o["case"] for o in paired if float(o["round_gain_percent"]) <= 0}
    f.text(.077,.128,f"폭 간 차이가 양수인 완결 시드는 {positive}/{complete}개입니다. 방향 판정에는 완결 시드 3개 이상이 필요합니다.\n"
                     f"폭 4,096에서 이득이 1% 이상인 완결 시드는 {passes}/{complete}개였습니다.\n"
                     f"보조 분석에서 두 실행 순서 모두 융합이 빨랐던 조합은 {len(cases-negative)}/{len(cases)}개였습니다.",
           fontsize=9,color=INK,linespacing=1.6)
    link(f,.077,.090,"구간별 처리량 CSV", "periods.csv")
    link(f,.32,.090,"실행 순서별 비교 CSV", "order-check.csv")
    pdf.savefig(f)
    plt.close(f)


def hours_page(pdf, number, hours, units):
    f = page("5시간의 H100 사용 기록", "한국시간 기준 한 시간 단위로 집계한 원격 실행 시간, GPU 이벤트 시간, 측정 구간 안의 장치 표본", number)
    bench = sum(float(h["benchmark_wall_s"]) for h in hours)/60
    event = sum(float(h["measured_cuda_s"]) for h in hours)/60
    samples = sum(int(h["in_period_samples"]) for h in hours)
    for x, number_text, label in [(.075,f"{bench:.1f}분","검증된 원격 실행"),(.376,f"{event:.1f}분","처리량 측정 CUDA 이벤트"),(.695,f"{samples:,}건","측정 구간의 장치 표본")]:
        f.text(x,.741,number_text,fontsize=25,color=TEAL)
        f.text(x,.704,label,fontsize=9,color=MUTED)
    block_rows = []
    for h in hours:
        local = [datetime.fromisoformat(h[k]).astimezone(KST).strftime("%H:%M") for k in ("start_utc","end_utc")]
        busy = f'{float(h["median_gpu_busy_pct"]):.0f}%' if h["median_gpu_busy_pct"] else "·"
        power = f'{float(h["peak_power_w"]):.1f}' if h["peak_power_w"] else "·"
        vram = f'{float(h["peak_vram_mib"])/1024:.2f}' if h["peak_vram_mib"] else "·"
        block_rows.append(("–".join(local),h["completed_units"],f'{float(h["benchmark_wall_s"])/60:.1f}',
                           f'{float(h["measured_cuda_s"])/60:.1f}',f'{int(h["in_period_samples"]):,}',
                           busy,power,vram))
    grid(f,.614,["시간 (KST)","완료","원격 분","CUDA 분","표본 수","busy 중앙","최고 W","최고 GiB"],
         [.145,.272,.359,.454,.555,.654,.76,.872],block_rows,step=.042,font=9)
    count = len(units)
    groups = Counter(unit["study"] for unit in units)
    end = datetime.fromisoformat(hours[-1]["end_utc"]).astimezone(KST).strftime("%H:%M:%S")
    f.text(.076,.327,f"14:29:27부터 {end}까지 종료 기록이 검증된 측정은 총 {count}건입니다.",fontsize=12,color=INK)
    f.text(.077,.292,f"폭 스크리닝 {groups['width-dispatch']}건 · 기존 조건 재측정 {groups['projection-historical']}건 · "
                      f"새 공통 시드 {groups['projection-paired']}건 · 수치 검증 {groups['projection-qualify']+groups['projection-historical-q']}건 · "
                      f"종료 시점 재측정 {groups['projection-bookend']}건",fontsize=8.5,color=MUTED)
    f.text(.077,.239,"원격 실행에는 초기화와 수치 검증이 포함됩니다. CUDA 시간은 각 장시간 처리량 구간에서 직접 잰 값입니다.\n"
                      "여덟 스트림의 동시 실행은 한 번만 셌고, 워밍업은 제외했습니다. 경계에 걸친 GPU 구간은 끝난 시간대에 넣었습니다.",
           fontsize=9,color=MUTED,linespacing=1.6)
    f.text(.077,.152,"장치 표본은 폭 스크리닝의 nvidia-smi와 투영 체인의 NVML에서 수집했습니다. 표본 간격은 실험마다 다릅니다.\n"
                      "표의 busy 값은 관측된 순간의 중앙값입니다. 이전 날짜의 기준 실험은 오늘의 사용량에서 제외했습니다.",
           fontsize=9,color=MUTED,linespacing=1.6)
    link(f,.077,.094,"측정별 해시와 원본", "session-units.csv")
    link(f,.33,.094,"시간별 사용량 CSV", "session-hours.csv")
    link(f,.58,.094,"전체 실험 기록", "SESSION.md")
    pdf.savefig(f)
    plt.close(f)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--width-revision",required=True,help="Git revision containing the audited width-dispatch portfolio PDF.")
    p.add_argument("--session-data",type=Path,default=RESULTS)
    p.add_argument("--font",type=Path,help="Korean-capable TrueType font (default: installed Noto Sans KR).")
    p.add_argument("--output",type=Path,default=ROOT/PDF)
    args = p.parse_args()
    if args.font:
        font_manager.fontManager.addfont(args.font)
        font = font_manager.FontProperties(fname=args.font).get_name()
    else:
        font_manager.findfont("Noto Sans KR",fallback_to_default=False)
        font = "Noto Sans KR"
    plt.rcParams.update({"font.family":font,"font.size":9,"pdf.fonttype":42,"axes.unicode_minus":False})
    rev = subprocess.check_output(["git","rev-parse","--verify","--end-of-options",args.width_revision+"^{commit}"],
                                  cwd=ROOT,text=True).strip()
    base = PdfReader(BytesIO(subprocess.check_output(["git","show",f"{rev}:{PDF.as_posix()}"],cwd=ROOT)))
    summary = json.loads((RESULTS/"summary.json").read_bytes())
    hours, units, orders = [read_table(args.session_data/name) for name in ("session-hours.csv","session-units.csv","order-check.csv")]
    expected = {r["key"] for r in summary["rows"]}
    if expected != {r["case"] for r in orders if r["collection"] != "archived_original"}:
        raise ValueError("Regenerate the session tables for the same completed comparisons first.")
    new_pages = BytesIO()
    n = len(base.pages)
    with PdfPages(new_pages) as pdf:
        gain_page(pdf,n+1,summary)
        seeds_page(pdf,n+2,summary,orders)
        hours_page(pdf,n+3,hours,units)
    writer = PdfWriter()
    writer.append(base)
    writer.append(PdfReader(new_pages))
    writer.add_outline_item("커널 및 폭별 측정 기록",0)
    writer.add_outline_item("11월 29일 · 출력 폭에 따른 융합 이득",n)
    writer.add_outline_item("공통 시드별 비교",n+1)
    writer.add_outline_item("H100 사용량",n+2)
    writer.open_destination = writer.pages[n]
    writer.add_metadata({"/Title":"H100 RMSNorm 연구 누적 기록","/Subject":"폭별 커널과 투영 체인 비교 및 H100 사용량"})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("wb") as output:
        writer.write(output)
    print(f"{len(writer.pages)} pages, including {n} preceding portfolio pages.")


if __name__ == "__main__":
    main()
