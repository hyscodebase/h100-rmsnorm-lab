# P1 에너지 비교의 조건부 실행기

현재 계획은 `registered=false`다. 앞선 4-warp buffer 파이프라인의 전체 18단위·72기간 종료 자료와 P1 여섯 시드의 wall/CUDA 처리량 기준을 공개·검토하고, 실제 publication·summary·primary·report 해시를 채우기 전에는 실행할 수 없다. 이 코드를 준비하며 SSH·GPU 작업을 실행하지 않았다. 새 4-warp 자격 검증의 양성 16단위 자료, 같은 C ELF `86163…`, source pin과 build manifest도 별도로 확인한다. 기존 양성 자격 검증만으로 새 에너지 실험을 시작하지 않는다.

조정기는 P1만 사용한다. pilot 7300 한 단위에서 두 구현의 R8 보정 자료를 수집하고, 고정된 B를 실제 파일럿과 TIMING_PIN에 묶는다. 조건별 CUDA-event 중앙값에 근거한 30초 목표와 최대 90초 wall 투영 제한을 확인한다. 파일럿 공개·검토 후에만 7301–7306의 여섯 timing 단위를 시작할 수 있다. 한 단위는 ABBA 또는 BAAB 네 기간이며 전체 24기간이다. 각 순서는 세 시드씩 사용한다. 파일럿 자료와 held-out 결과를 합쳐 독립 표본으로 취급하지 않는다.

`ablation_summary`, `matched_audit`, `ablation_pin_sha256`은 호환을 위한 기존 필드 이름이다. 이 입력은 새 4-warp 자격 검증 자료를 가리킨다. `source_pin`은 그 자격 검증의 핀이고 `pipeline_pin`은 이 에너지 연구의 새 핀이다. 새 핀은 protocol·energy endpoint·runtime·재사용 의존성·public CLI·공용 lock·조정기 등 계약에서 요구하는 실제 파일 전체를 포함해야 한다. 계획의 임시 값이나 가짜 파일을 실제 증거로 사용할 수 없다.

CPU 확인 명령:

```sh
python3 -B experiments/current-four-energy-p1/cli.py dryrun
python3 -B experiments/current-four-energy-p1/campaign.py --dry-run
python3 -B experiments/current-four-energy-p1/test_lifecycle.py
python3 -B experiments/current-four-energy-p1/test_campaign.py
```

실행 전 `campaign-config.example.json`을 별도 검토 설정으로 복사하고 실제 경로와 검토 링크를 지정한다. `reviewed=false`와 `REPLACE`는 실행을 거부한다. 비밀번호·토큰·키는 넣지 않는다. 등록 후 명령 형태는 `campaign.py --config /ABSOLUTE/REVIEWED/config.json` 뒤에 `--status`, `--pause`, `--resume`, `--pilot`, `--run`을 붙인다. `--status`, `--pause`, `--resume`은 로컬 전용이고, `--resume`은 정지 표시만 지우며 실행하지 않는다.

등록 검사가 설정·상태·SSH 접근보다 먼저다. 그 뒤 전체 선행 양성 증거와 source/controller/pin/build 바이트를 검증한다. Mac 검사는 Linux 실행 capability를 만들지 않는다. 원격 public `cli.py qualify` 한 단위만 보내고, 그 CLI가 실제 source/build/qualification gate와 lock을 다시 확인한다. 원격 반복 대기열과 `_worker` 직접 호출, 외부 `flock` 중첩을 사용하지 않는다. Mac 연결이 끊기면 다음 단위는 시작되지 않는다.

에너지 endpoint 계측이 유효하지 않으면 `energy_inconclusive`(rc 3)로 닫힌 기록·부분 기간·원본 계측·아티팩트를 보존하고 대기열을 멈춘다. 이를 수치 통과나 에너지 개선으로 바꾸지 않으며 기간·단위를 자동 재실행하지 않는다. 수치 실패는 `numerical_rejection`(rc 2)로 보존하고 멈춘다. source/build/runtime/운송 오류(rc 1 또는 불명확한 종료)도 자동 재시도하지 않는다. 완료·음성·inconclusive 기록을 재개 때 다시 검증하며, 이미 닫힌 작업을 중복 제출하지 않는다. rolling NVML polling을 에너지 endpoint 계측으로 대신하지 않는다.

공용 잠금은 기존 RMSNorm 실행기와 같은 `${TMPDIR:-/tmp}/rmsnorm-vllm-${UID}.lock`이다. public supervisor가 worker 종료까지 lock을 보유하며, worker는 상속 FD·실제 부모 PID·Linux parent-death 보호를 확인한 뒤에만 runtime을 import한다. TERM/HUP/INT와 유한 timeout은 전체 worker group을 종료·수거하고 불확실한 마지막 checkpoint를 남긴다. checkpoint 이후 GPU 호출 수를 0으로 추정하지 않는다.

호스트는 `traithon-h100`, lab과 주 환경은 기존 검토 경로를 사용한다. remote 경로는 Data 아래로 제한하고 upstream source의 정확한 `/tmp/h100-vllm034-cu126/src/vllm` 경로 하나만 예외다. `LD_LIBRARY_PATH=primary/lib`, 정확한 lab의 process-local Git trust와 검토 환경을 요청·실제 supervisor 영수증에 결합한다. TMPDIR은 보존한다. 기존 frozen 연구나 전역 설정은 바꾸지 않는다.

request, public stdout/stderr, returncode, 원본 archive, 실제 JSON과 선언된 컴파일 파일의 SHA를 남긴다. tar는 총 64 MiB·파일당 16 MiB로 제한하며 안전한 상대경로의 일반 파일만 읽는다. 링크·중복·상위 경로를 거부한다. 미완성 archive와 stderr도 보존한다. `--pause`는 현재 단위의 종료·수집·원자적 저장 뒤 적용된다. 입력·pin·source·config가 달라지거나 실패·고아 기록이 있으면 수동 검토 전 재개를 거부한다. 자동 commit/push/PR은 하지 않는다.

테스트는 private 임시 디렉터리와 명시적 CPU 합성 자료만 사용한다. 이는 실제 Linux 에너지 counter·CUDA·GPU 통합 검증이 아니다. 실제 계측 범위와 판정은 [PLAN.md](PLAN.md)의 등록된 계약을 따른다.
