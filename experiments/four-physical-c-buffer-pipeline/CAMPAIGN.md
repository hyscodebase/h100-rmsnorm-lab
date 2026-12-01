# 로컬 실행 조정기: 등록된 유한 단위 실행

`plan.json`은 `registered=true`로 등록되어 있다. 새 4-warp 후보의 16개 전체 자격 검증과 독립 검토를 완료하고, 실제 PIPELINE_PIN·검토 설정·양성 파일럿·TIMING_PIN을 공개한 뒤 held-out 측정을 시작했다. 최신 완료 수와 측정값은 [결과 보고서](../../results/four-physical-c-buffer-pipeline/REPORT.md)와 [원자료를 검증한 요약](../../results/four-physical-c-buffer-pipeline/summary.json)에 기록한다. 이 문서는 실행·중단·재개 방법을 설명한다. 과학적 범위와 고정 설계는 [PLAN.md](PLAN.md)에 있다.

자격 검증 원자료 revision은 `e06a81d0d58ea851757879a8e0a1a326dd202fa3`, 실행 소스 revision은 `005f08eccf1f9d4e76c7bd3452e64f6e2041c017`이다. 파일럿 seed 7100의 공개 revision은 `494406e2a73df00b6d7e158f6af03d72b660b119`, 고정 작업량 B=78의 TIMING_PIN 공개 revision은 `0a9c82477bf0517e989459ec6a51e084adba6d69`이다. 파일럿과 held-out 측정은 별도로 집계하며, 부분 결과로 최종 채택 결론을 내리지 않는다.

이 조정기는 원격 **public `cli.py qualify` 한 건만** 실행한 뒤 실제 종료 JSON과 모든 선언된 컴파일 산출물을 가져온다. `_worker` 직접 호출이나 외부 `flock`, 원격 반복 대기열은 사용하지 않는다. Mac이 끊기면 다음 단위는 시작되지 않는다. 이미 시작한 단위는 public supervisor의 유한 종료 절차를 따른다.

## 등록·공개 경계

등록 전에는 새 4-warp 자격 검증의 공개·검토된 16개 양성 종료 결과와 보고서, 동일한 원본 C ELF/빌드 근거, 독립 matched audit, 4-warp 검증의 SOURCE_PIN과 이 파이프라인의 PIPELINE_PIN을 준비해야 한다. 기존 8-warp 후보의 양성 결과만으로 실행하지 않는다. SOURCE_PIN은 앞선 4-warp 자격 검증의 핀이며 이 파이프라인의 핀으로 대체하지 않는다. PIPELINE_PIN에는 CLI·공용 잠금·조정기를 포함한 과학 실행 파일의 실제 Git 바이트가 포함되어야 한다. 핀 자체의 SHA를 자신이 해시하는 plan에 넣는 순환 참조는 만들지 않는다.

`ablation_summary`, `matched_audit`, `ablation_pin_sha256` 등 기존 public 인자·필드 이름은 전송 호환을 위해 유지한다. 이 이름이 가리키는 입력은 새 4-warp 검증 자료이며 기존 8-warp 자료로 대신할 수 없다. 두 구현·72 GiB 고정 할당·P=1/64/1152·R8·1152 reset/norm 쌍·2304 kernel node와 센서 방식은 기존 실험과 같다. B는 새 4-warp 후보이며 reset kernel은 8-warp다. 실제 성능·자원 관측은 위 결과 보고서를 따른다.

`campaign-config.example.json`은 `reviewed=false`와 `REPLACE` 경로로 실행을 거부한다. 별도 설정 파일에 실제 경로와 검토 링크를 넣고 검토한다. 비밀번호·토큰·개인 키를 넣지 않는다. 로컬 입력·상태·출력은 이 checkout 안의 절대 경로이며, 검토된 입력은 조정기의 가변 출력 폴더와 분리한다. 원격 lab·주 환경은 고정이고, `upstream_source`만 정확한 `/tmp/h100-vllm034-cu126/src/vllm` 경로를 예외로 허용한다. 나머지는 전용 Data 경로 안에 둔다.

실제 실행 단계는 둘로 나뉜다.

1. `--pilot`은 seed 7100, pool 미지정의 public 단위 **한 개**를 실행한다. 이 단위 안에서 두 구현과 세 pool의 파일럿 조건을 검사한다. 조건별 출력을 가짜로 채워 넣거나 일부 조건으로 작업량을 정하지 않는다.
2. 실제로 닫힌 양성 파일럿 원본을 공개하고, 그 Git revision·원본 SHA·동일 소스/빌드 자격·고정 재생 작업량을 묶은 TIMING_PIN을 동결한다. 이 시점에도 조정기가 공개나 등록을 자동 수행하지 않는다.
3. `--run`은 그 공개 파일럿과 TIMING_PIN을 CPU에서 확인한 뒤 plan의 순서대로 18개 held-out 단위를 하나씩 실행한다. 파일럿의 실제 원본 바이트·핀·입력 또는 작업량이 바뀌면 거부한다. CLI 자체도 timing pin을 다시 검사한다.

파일럿과 timing은 각각 `state_dir/pilot`, `state_dir/timing`에 다른 고정 binding을 가진다. TIMING_PIN이 추가되는 것은 새 timing 단계의 입력이며 과거 파일럿 binding을 고쳐 쓰지 않는다. `results_dir/<stage>/records`에는 원격 원본 JSON과 동일한 바이트를 저장한다. timing 설정의 `pilot_record`는 조정기 가변 출력 폴더에서 떼어 공개한 원본 사본을 가리켜야 한다.

## 중단·재개

아래 상태·중단 명령은 로컬 파일만 다루며 GPU나 SSH를 조회하지 않는다. 예시는 실제로 검토한 설정 파일 경로로 바꿔 사용한다.

```sh
python3 -B experiments/four-physical-c-buffer-pipeline/campaign.py --dry-run
python3 -B experiments/four-physical-c-buffer-pipeline/campaign.py --config /ABSOLUTE/REVIEWED/config.json --status
python3 -B experiments/four-physical-c-buffer-pipeline/campaign.py --config /ABSOLUTE/REVIEWED/config.json --pause
python3 -B experiments/four-physical-c-buffer-pipeline/campaign.py --config /ABSOLUTE/REVIEWED/config.json --resume
```

`--pause`는 현재 단위의 원본 수신·검증·원자적 저장 후 다음 단위 전에 적용된다. `--resume`은 공통 PAUSED 표시만 지우며 실행을 시작하거나 실패 기록을 삭제하지 않는다. 등록·검토 후의 실행 명령은 `--pilot` 또는 `--run`이다. 이미 완료한 파일럿을 다시 실행하거나 새 조정기를 중복 실행하지 않는다. 재개할 때는 기존 설정과 상태를 먼저 확인한다.

재개 시 원래 binding, 동일 config/plan/핀/manifest/의존 소스, 닫힌 receipt, SSH 원본 archive, 추출 파일, canonical JSON과 산출물 해시를 다시 확인한다. 중간 종료·오류·불명확한 진행 상태·고아 파일은 보존하고 자동 재시도하지 않는다. 원격 단위 디렉터리도 이미 있으면 덮어쓰지 않는다. 검토 없이 상태를 지워 GPU 작업을 다시 제출하지 않는다.

수치 실패(`numerical_rejection`, rc 2)는 닫힌 음성 원자료로 보존한 뒤 대기열을 멈춘다. 소스·빌드·실행·운송 오류(rc 1 또는 불명확한 종료)는 다음 단위를 시작하지 않는다. 파일럿 실패에서 held-out 실행으로 넘어가지 않는다. 중단된 timing 자료가 있으면 완료된 period와 체크포인트를 남기며 GPU 호출이 0이었다고 추정하지 않는다.

## 잠금·환경·보존 범위

public supervisor는 `${TMPDIR:-/tmp}/rmsnorm-vllm-${UID}.lock`을 작업자 전체 종료까지 보유한다. 작업자는 검증한 inherited FD와 실제 부모 PID가 있어야 하며, Linux parent-death guard를 런타임 import 전에 설정한다. TERM/HUP/INT와 유한 timeout은 작업자 그룹을 종료·회수하고 불확실한 체크포인트를 남긴다. 보조 GPU lock 구현은 검토된 이전 구현과 동일한 바이트를 유지한다.

검토 환경은 primary Python/GCC와 실제 CUDA prefix를 명시한다. `LD_LIBRARY_PATH`는 primary/lib만, Git `safe.directory`는 정확한 lab 한 경로만 허용한다. SSH 환경에서는 HOME·사용자·언어·TMPDIR만 보존하며 CUDA 마스크, Python 경로 주입, 외부 lock FD는 넘기지 않는다. TMPDIR을 유지하여 공용 잠금 파일의 이름 공간을 바꾸지 않는다. 실제 public supervisor 환경도 운송 영수증에 보관한다.

원본 request, stdout/stderr, returncode, archive, 실제 JSON, 모든 선언된 컴파일 파일과 SHA를 저장한다. tar는 64 MiB, 개별 파일은 16 MiB로 제한하고 안전한 상대경로의 일반 파일만 읽는다. 링크·중복·상위 경로는 거부한다. 로컬 인터럽트 시 남은 부분 archive와 stderr는 해석 없이 보존하고 수집 완료로 인정하지 않는다. period/NVML 관측은 runtime의 실제 JSON에 남는다. 조정기는 Git commit/push/PR, 설치, 배포 또는 원격 반복 루프를 실행하지 않는다.

## CPU 검증

```sh
python3 -B experiments/four-physical-c-buffer-pipeline/test_lifecycle.py
python3 -B experiments/four-physical-c-buffer-pipeline/test_campaign.py
```

테스트는 private 임시 디렉터리에서 공용 잠금 충돌·부모 신호 정리·불명확한 재개 거부·동일 binding 재개·파일럿 및 timing 음성 종료·운송/산출물 변조 거부를 확인한다. 조정기 테스트의 수치 자료와 바이너리는 명시적인 CPU 가상 자료이며 과학 결과로 출력하지 않는다. 순수 JSON record 검사도 실제 프로토콜 함수로 확인하지만 H100·CUDA 통합 검증은 아니다.
