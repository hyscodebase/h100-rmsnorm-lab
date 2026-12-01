"""Source-backed Korean supplement for three completed packing cohorts."""
import csv
import hashlib
import io
import json
from pathlib import Path
import statistics
import subprocess
import sys
from urllib.parse import quote
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image,Preformatted

ROOT=Path(__file__).resolve().parents[2]
REF='15f8a4ae014e60252d3939506edf5866a1a3696f'
URL='https://github.com/hyscodebase/h100-rmsnorm-lab/blob/'+REF+'/'
FONT=Path('/System/Library/Fonts/Supplemental/AppleGothic.ttf')
DEST=ROOT/'output/pdf/H100_20261201_패킹비교_재현성_보충보고서.pdf'
NS=['two-physical-c-buffer-pipeline','four-two-packing-pipeline','packing-exact-repeat']
LABEL=['2패킹 대 C','4패킹 대 2패킹','동일 입력 반복']
NAVY=colors.HexColor('#17363E');TEAL=colors.HexColor('#087E83');PALE=colors.HexColor('#EDF5F5')
GREY=colors.HexColor('#58676D');INK=colors.HexColor('#24373D')
W=A4[0]-88
inputs={}


def read(path):
    raw=(ROOT/path).read_bytes();inputs[str(path)]=hashlib.sha256(raw).hexdigest();return raw


def obj(path):return json.loads(read(path))
def csvrows(path):return list(csv.DictReader(io.StringIO(read(path).decode())))
def link(path,label):return '<a color="#087E83" href="'+URL+quote(path,safe='/')+'">'+escape(label)+'</a>'


def main():
    pdfmetrics.registerFont(TTFont('KR',str(FONT)))
    styles={n:ParagraphStyle(n,fontName='KR',fontSize=size,leading=leading,textColor=color,
        wordWrap='CJK',spaceAfter=after) for n,size,leading,color,after in (
        ('title',27,36,NAVY,16),('h1',18,26,NAVY,15),('h2',12,19,TEAL,8),
        ('body',9.7,16,INK,10),('small',8,12,GREY,8),('cell',8,12,INK,0),('white',8,12,colors.white,0),
        ('mono',7,10,GREY,7),('metric',20,28,TEAL,5))}
    def p(text,style='body'):return Paragraph(text,styles[style])
    story=[]
    def add(text,style='body'):story.append(p(text,style))
    def page(title):
        if story:story.append(PageBreak())
        add(title,'h1')
    def table(headers,rows,widths=None):
        data=[[p(str(v),'white') for v in headers]]+[[p(escape(str(v)),'cell') for v in row] for row in rows]
        t=Table(data,colWidths=widths or [W/len(headers)]*len(headers),repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),TEAL),('VALIGN',(0,0),(-1,-1),'TOP'),
            ('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),
            ('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7),
            ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,PALE]),('LINEBELOW',(0,0),(-1,0),.5,TEAL)]))
        story.extend([t,Spacer(1,13)])
    def figure(path,width=W):
        from reportlab.lib.utils import ImageReader
        read(path);iw,ih=ImageReader(str(ROOT/path)).getSize()
        story.extend([Image(str(ROOT/path),width=width,height=width*ih/iw),Spacer(1,9)])

    summaries=[];primary=[];reviews=[]
    for ns in NS:
        s=obj(f'results/{ns}/summary.json')
        if s['dataset_state']!='complete' or s['successful_timing_units']!=18 or s['observed_admitted_periods']!=72:
            raise ValueError('Only complete audited cohorts are admitted')
        summaries.append(s);primary.append(csvrows(f'results/{ns}/primary.csv'));reviews.append(obj(f'results/{ns}/FINAL_REVIEW.json'))
    paired=obj('results/packing-exact-repeat/paired-comparison/comparison.json')
    if paired['state']!='complete' or paired['matched_closed_units']!=18:raise ValueError('Incomplete paired repeat')
    for command in (['experiments/two-physical-c-buffer-pipeline/report.py','--verify'],
        ['experiments/four-two-packing-pipeline/report.py','--verify'],
        ['experiments/four-two-packing-pipeline/report.py','--results','results/packing-exact-repeat','--verify'],
        ['analysis/packing-repeat/compare.py','--verify']):
        subprocess.run([sys.executable,'-B',*command],cwd=ROOT,check=True,capture_output=True)
    event_minutes=sum(s['total_admitted_cuda_event_seconds'] for s in summaries)/60

    add('H100 RMSNorm Lab / Measurement supplement','small')
    story.append(Spacer(1,28));add('패킹 비교와<br/>동일 입력 재현성','title')
    add('2026년 12월 1일<br/>완료된 세 코호트의 근거, 한계, 원자료 연결','h2')
    story.append(Spacer(1,22))
    table(['완료된 수집 범위','합산된 측정 구간'],[['54개 단위 / 216개 구간',f'CUDA 이벤트 {event_minutes:.2f}분']], [W/2,W/2])
    add('핵심 결론','h2')
    add('직접 비교에서 4패킹은 2패킹보다 빨랐지만, 정해둔 일관된 5% 채택 기준에는 도달하지 못했다. 동일 소스와 입력으로 다시 측정한 18개 조건의 성능비 변화는 두 시계 모두 1% 이내였다. 기존 C 기준은 유지한다.')
    add('이 문서는 2패킹 대 현재 C, 4패킹 대 2패킹, 동일 입력 반복의 완료 자료만 다룬다. 합산 시간은 서로 다른 코호트의 측정 구간을 더한 값이며 연속 GPU 가동 시간이나 전체 세션 사용률이 아니다.')
    add('진행 중인 512행 대 2,048행 후속 연구의 부분 결과는 이 보고서의 최종 결과 표에 포함하지 않는다. 표본 수, 기준, 원본 기록을 코호트별로 구분한다.','small')
    add(link('README.md','저장소와 대표 결과')+'  |  '+link('results/packing-exact-repeat/REPRODUCE.md','오프라인 재현 안내'),'small')
    add('검토 범위: 모델 내부의 코드·자료 검토와 재현 검사. 독립된 사람의 심사 또는 논문 동료심사를 뜻하지 않는다.','small')

    page('01  무엇을 비교했는가')
    table(['코호트','A / B','입력·실행량','완료 범위'],[
        [LABEL[0],'현재 C / 2패킹','7601-7606 / 78묶음','18단위·72구간'],
        [LABEL[1],'4패킹 / 2패킹','7701-7706 / 79묶음','18단위·72구간'],
        [LABEL[2],'4패킹 / 2패킹','동일 7701-7706 / 79묶음','18단위·72구간']], [105,125,145,W-375])
    add('한 R8 묶음은 그래프를 8회 재생하며, 그래프는 1,152개의 직렬 입력 복원·정규화 쌍을 담는다. 네 출력 텐서의 총 할당은 72GiB이고 활성 풀은 1·64·1,152다. 표의 A·B는 비교 구현의 라벨이다.','small')
    add('한 H100, 한정된 합성 작업','h2')
    add('입력은 2,048행 × 4,096열 BF16이다. 각 시드에서 생성한 불변 X·R·가중치를 반복 사용한다. 각 정규화 앞에 입력을 복원하며, 두 출력과 모든 활성 슬롯을 실제 C 기준 출력과 비교한다. 두 후보의 원래 PTX·cubin·레지스터/스필 정보와 소스·포인터·그래프·여유 메모리 검사도 보존한다.')
    add('측정값은 복원과 정규화가 합쳐진 처리량이다. 순수 연산자 지연, 실제 HBM 대역폭, 서빙 엔진의 성능을 직접 측정한 값으로 확대하지 않는다. 패킹은 스레드별 일 배치·워프 수·레지스터 할당을 함께 바꾸므로 워프 수나 레지스터 압력의 단독 인과 효과를 식별하지 않는다.')
    table(['검증 경계','보존하는 근거'],[['준비와 캡처','고정 소스·입력·빌드, 원래 바이너리, 직렬 그래프'],['구간 전후','신선한 C 기준, 전체 활성 출력, 불변 입력·포인터'],['측정 구간','호스트·CUDA 이벤트 시간, R8 추적, NVML 원표본'],['종료와 전송','감독 프로세스 종료, 원본 전송, 해시·재개 영수증']], [105,W-105])
    add('실측 스택: H100 80GB HBM3, 드라이버 550.144.03, Torch 2.14.0+cu126, Triton 3.8.0. 별도 CUDA 12.9 컴파일러를 쓴 검증용 혼합 마이너 버전 환경이며 기본 서빙 엔진 배포를 의미하지 않는다.','small')

    def comparison_page(index,title,fig,description):
        ns=NS[index];rows=primary[index];page(title);add(description)
        figure(f'results/{ns}/figures/{fig}.png')
        data=[]
        for pool in (1,64,1152):
            rr=[r for r in rows if int(r['pool'])==pool]
            vals=[float(r['wall_ratio_B_over_A']) for r in rr];events=[float(r['cuda_ratio_B_over_A']) for r in rr]
            data.append([pool,'6 / 6',f'{statistics.median(vals):.6f}',f'{statistics.median(events):.6f}',f'{min(vals):.6f} - {max(vals):.6f}'])
        table(['활성 풀','시드 수','호스트 B/A 중앙값','이벤트 B/A 중앙값','호스트 관측 범위'],data,[55,55,105,105,W-320])
        add('B/A는 백엔드별 두 구간의 호출/초 중앙값을 먼저 구한 뒤 같은 시드 안에서 나눈 비율이다. 표의 범위는 관측 최솟값·최댓값이며 신뢰구간이 아니다. 그림과 표는 같은 원자료를 서로 다른 정밀도로 표현한다.','small')
        add(link(f'results/{ns}/REPORT.md','전체 보고서와 모든 시드')+'  |  '+link(f'results/{ns}/REPRODUCE.md','재현 명령'),'small')
    comparison_page(0,'02  2패킹 대 현재 C','two-physical-c-buffer-pipeline-gains',
        'A는 현재 C, B는 2패킹이다. 세 풀에서 호스트 B/A 중앙값은 모두 1보다 작았다. 후보의 일관된 5% 개선 기준을 충족하지 못해 현재 C를 유지했다.')
    comparison_page(1,'03  4패킹 대 2패킹','four-two-packing-pipeline-gains',
        'A는 4패킹, B는 2패킹이며 C는 시간에 포함하지 않는 정확도 기준이다. 4패킹의 호스트 A/B 우위 중앙값은 풀 1·64·1,152에서 각각 3.25%·4.10%·3.91%였다. 18개 짝 비교 모두 A를 지지했지만 어느 방향도 사전의 일관된 5% 기준을 충족하지 못했다.')

    page('04  같은 입력으로 다시 측정했을 때')
    add('동일 소스·바이너리·입력·기준 출력·실행량·순서를 유지한 별도 코호트를 수집했다. 반복마다 원 실험과의 일치 증명을 남겼고 18개 모두 통과했다. 파일럿은 기존 기록을 재사용했으며 새 GPU 보정 측정으로 세지 않는다.')
    figure('results/packing-exact-repeat/figures/paired-temporal-change.png')
    table(['지표','호스트 시간','CUDA 이벤트'],[['성능비 변화의 최솟값',f"{min(100*r['wall_fractional_change'] for r in paired['rows']):.6f}%",f"{min(100*r['cuda_event_fractional_change'] for r in paired['rows']):.6f}%"],['성능비 변화의 최댓값',f"{max(100*r['wall_fractional_change'] for r in paired['rows']):.6f}%",f"{max(100*r['cuda_event_fractional_change'] for r in paired['rows']):.6f}%"],['선택한 ±1% 범위 충족','18 / 18','18 / 18']], [W/3,W/3,W/3])
    add('변화는 (반복 B/A)/(원래 B/A)-1이다. 이는 같은 날 한 H100에서 동일 입력을 연속 코호트로 반복한 기술적 관측이다. 같은 시드 라벨을 12개의 독립 시드로 세지 않으며 다른 날짜·기기까지의 재현성을 증명하지 않는다. 원래 5% 채택 기준도 그대로 유지한다.')
    add(link('results/packing-exact-repeat/paired-comparison/REPORT.md','조건별 짝 비교')+'  |  '+link('results/packing-exact-repeat/COHORT_SCOPE.md','코호트와 재사용 파일럿의 범위'),'small')

    page('05  자원 표본의 범위와 계측 공백')
    quality=[]
    for i,ns in enumerate(NS):
        points=[r for r in csvrows(f'results/{ns}/nvml.csv') if r['status']=='valid']
        audit=obj(f'results/{ns}/telemetry-audit/AUDIT.json')['groups'][0]
        records=[obj(p.relative_to(ROOT)) for p in sorted((ROOT/f'results/{ns}/collected/timing/records').glob('*.json'))]
        if len(records)!=18:raise ValueError('Quality table requires all18 canonical records')
        incomplete=sum(p['telemetry'].get('coverage_complete') is not True for d in records for p in d['periods'])
        quality.append([LABEL[i],f"{summaries[i]['total_admitted_cuda_event_seconds']/60:.3f}",len(points),f'{incomplete} / 72',audit['internal_gaps_over_1_5_seconds'],audit['query_end_after_period_end_count']])
    table(['코호트','이벤트 분','유효 NVML','불완전 구간','내부 공백','질의 종료 초과'],quality, [100,67,76,83,83,W-409])
    add('내부 공백은 인접 표본 시작 시각이 1.5초보다 벌어진 경우의 수다. 질의 종료 초과는 구간 안에서 시작한 센서 질의가 구간 종료 후 끝난 경우다. 유효한 자원 필드가 있어도 연속 관측이 완전하다는 뜻은 아니다.','small')
    add('100% 표본 중앙값의 의미','h2')
    add('세 코호트 각각의 유효 NVML 표본 사용률 중앙값은 100%, 관측 최대 장치 메모리는 약 73.38GiB였다. 이는 측정 구간에 남은 점 표본의 통계다. 전체 세션 사용률 평균이나 공백 동안의 상태를 뜻하지 않는다. NVML의 호스트 질의 구간에는 Python 처리·스케줄링·여러 호출이 섞여 있으므로 API 자체의 지연이나 GIL·드라이버 원인으로 단정하지 않는다.')
    add('에너지와 수명주기','h2')
    add('불완전한 전력 점 표본으로 에너지 절감을 계산하지 않는다. 측정 이벤트 시간, 구간 호스트 시간, 프로세스 수명주기와 전송 시간을 각각 남겼다. 앞선 2패킹 대 C 연구의 전송 복구로 생긴 약 1,486.88초 간격도 GPU 연속 가동으로 세지 않았다. 닫힌 원격 결과를 나중에 내려받았으며 같은 GPU 작업을 다시 실행한 것으로 처리하지 않았다.')
    for ns in NS:add(link(f'results/{ns}/telemetry-audit/AUDIT.md',ns+' 센서 감사'),'small')
    add('원자료에는 누락·부분 관측·실패·복구를 보존했다. 계측 공백은 처리량의 수치 결과와 구분해 해석하되, 원래의 완전 계측을 요구하는 엔지니어링 채택 규칙은 완화하지 않았다.','small')

    page('06  원자료 재현과 증거의 단계')
    add('각 ZIP을 새 폴더에 풀고 아래 명령을 실행하면 Python 표준 라이브러리만으로 자료·해시·표를 재현할 수 있다. Git·SSH·GPU·컴파일러·개인 .lab 디렉터리는 필요하지 않다. 이 검사는 보존된 증거의 재현이며 새 네이티브 실행을 뜻하지 않는다.')
    for bundle,label in [('two-physical-current-c-reproduction','2패킹 대 C'),('four-two-packing-reproduction','직접 패킹 비교'),('packing-exact-repeat-reproduction','원 실험 + 동일 입력 반복')]:
        metadata=obj('output/bundles/'+bundle+'.json');add(link('output/bundles/'+bundle+'.zip',label+' ZIP'),'h2')
        add(f"{metadata['members']}개 파일 / SHA-256: <font name='Courier' size='7.5'>{metadata['zip_sha256']}</font>",'small')
    commands=['python3 -B experiments/two-physical-c-buffer-pipeline/report.py --verify','python3 -B experiments/four-two-packing-pipeline/report.py --verify','python3 -B experiments/four-two-packing-pipeline/report.py --results results/packing-exact-repeat --verify','python3 -B analysis/packing-repeat/compare.py --verify']
    code_style=ParagraphStyle('code',fontName='Courier',fontSize=8,leading=12,textColor=GREY,spaceAfter=7)
    for command in commands:
        if ' --results ' in command:command=command.replace(' --results ',' \\\n  --results ')
        story.append(Preformatted(command,code_style))
    table(['증거 단계','이 보고서의 경계'],[['CPU·가짜 객체 검사','계약·시계·수명주기·손상 거부 검증. GPU 실행 증거와 구분'],['실제 H100 수집','닫힌 영수증·정확도·실제 바이너리·원본 시계와 센서 기록'],['오프라인 재현','원자료와 고정된 소스·핀·전송 해시를 다시 검증'],['독립 심사','모델 내부 검토이며 독립된 사람의 심사는 수행했다고 주장하지 않음']], [112,W-112])
    add('원본 C ELF는 약 437MB이며 증거 ZIP에서 제외했다. 네이티브 재실행에는 전체 Git 이력, 고정된 업스트림·빌드 산출물과 기록된 H100 환경이 추가로 필요하다.','small')

    def appendix(index,title):
        page(title);add('모든 수치는 닫힌 자료의 B/A 처리량 비율이며 인쇄 표는 소수점 여섯 자리로 반올림했다. 판단과 원자료는 전체 정밀도를 사용한다. 시드별 관측을 독립된 시간 표본이나 신뢰구간으로 바꾸지 않는다.','small')
        rows=sorted(primary[index],key=lambda x:(int(x['pool']),int(x['seed'])))
        table(['활성 풀','시드','호스트 B/A','이벤트 B/A','완전 계측'],[[r['pool'],r['seed'],f"{float(r['wall_ratio_B_over_A']):.6f}",f"{float(r['cuda_ratio_B_over_A']):.6f}",'예' if r['telemetry_complete']=='True' else '아니오'] for r in rows],[65,65,125,125,W-380])
        add(link(f'results/{NS[index]}/primary.csv','전체 정밀도 CSV')+'  |  '+link(f'results/{NS[index]}/REPORT.md','단위별 원자료 연결'),'small')
        add('요약 JSON SHA-256: <font name="Courier" size="7.5">'+inputs[f'results/{NS[index]}/summary.json']+'</font>','small')
    appendix(0,'부록 A  2패킹 대 현재 C - 18개 조건')
    appendix(1,'부록 B  직접 4패킹 대 2패킹 - 18개 조건')
    page('부록 C  동일 입력 반복 - 18개 짝 비교')
    add('호스트 원래·반복 열은 각각 B/A 비율이다. 변화율은 서로 다른 코호트를 같은 입력 조건별로 짝지어 계산했다. 두 시계 모두 모든 조건에서 선택한 ±1% 기술적 범위 안에 있었다.','small')
    table(['풀','시드','원래 B/A','반복 B/A','호스트 변화 %','이벤트 변화 %'],[[r['pool'],r['seed'],f"{r['wall_original_B_over_A']:.6f}",f"{r['wall_repeat_B_over_A']:.6f}",f"{100*r['wall_fractional_change']:.5f}",f"{100*r['cuda_event_fractional_change']:.5f}"] for r in paired['rows']],[45,55,100,100,105,W-405])
    add(link('results/packing-exact-repeat/paired-comparison/paired.csv','전체 짝 비교 CSV')+'  |  '+link('results/packing-exact-repeat/RUN_PIN.json','원 실험·반복 제어 소스 핀'),'small')
    add('원 자료 고정 리비전: <font name="Courier" size="7">3a7d0986664a364254aa15bd6e304d25de35a037</font><br/>반복 자료 고정 리비전: <font name="Courier" size="7">e6a103ced737c9315fc715855b85c901d1c517f0</font>','small')

    def footer(canvas,doc):
        canvas.setStrokeColor(TEAL);canvas.setLineWidth(.6);canvas.line(44,A4[1]-30,A4[0]-44,A4[1]-30)
        canvas.setFont('KR',7);canvas.setFillColor(GREY)
        canvas.drawString(44,24,'H100 RMSNorm Lab | 2026-12-01 | 완료된 세 코호트 보충 기록')
        canvas.drawRightString(A4[0]-44,24,str(doc.page))
    DEST.parent.mkdir(parents=True,exist_ok=True)
    doc=SimpleDocTemplate(str(DEST),pagesize=A4,rightMargin=44,leftMargin=44,topMargin=47,bottomMargin=43,
        title='H100 패킹 비교와 동일 입력 재현성 - 2026-12-01',author='hyscodebase / H100 RMSNorm Lab')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    from pypdf import PdfReader
    pdf=PdfReader(DEST);text='\n'.join(page.extract_text() or '' for page in pdf.pages)
    if len(pdf.pages)!=10 or any(not (page.extract_text() or '').strip() for page in pdf.pages):raise ValueError('Unexpected page count/empty page')
    if not all(phrase in text for phrase in ['패킹 비교','동일 입력','216','1,486.88','0.820469']):raise ValueError('Representative source text missing')
    manifest=dict(scope='Three completed cohorts only; rendered visual QA still required before publication',source_main=REF,pages=len(pdf.pages),
        measured_units=54,measured_periods=216,measured_cuda_minutes=event_minutes,PDF_sha256=hashlib.sha256(DEST.read_bytes()).hexdigest(),
        source_inputs_sha256=inputs,font_sha256=hashlib.sha256(FONT.read_bytes()).hexdigest(),build_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        all_four_offline_verifiers_pass=True,text_extraction_checks_pass=True,visual_QA=False)
    DEST.with_suffix('.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    print(json.dumps(dict(path=str(DEST),pages=len(pdf.pages),sha256=manifest['PDF_sha256'],measured_cuda_minutes=event_minutes)))


if __name__=='__main__':main()
