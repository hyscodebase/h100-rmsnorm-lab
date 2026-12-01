# 2-warp 후보의 유한 자격 검증 실행기

이 코드는 기존 검토된 final-round 후보의 16단위 검증 실행기를 바탕으로 새 2-warp 후보에 맞춘 준비 코드다. 새 후보는 아직 GPU 자격 검증을 통과하지 않았다. 계획은 등록되었으며, 동결된 SOURCE_PIN·새 source identity에 맞춘 build manifest·검토 설정과 실제 H100 진입 검사가 모두 갖춰져야 실행할 수 있다. 이전 후보의 통과 결과를 새 후보의 통과로 간주하지 않는다.

검증 그리드는 256/512/1024/2048행 × 6500/6501/7500/7501 시드의 16단위다. 6500/6501은 기존 자료와 입력을 맞출 시드이고, 7500/7501은 새 시드다. 각 단위는 8개 fixture를 두 번 비교하므로 구현별 16회, 전체 구현별 256회(두 구현 합계 512회) 정규화 연산을 호출한다. 첫 비교 128개와 재확인 128개는 독립 표본이라는 뜻이 아니다. 두 출력의 비트 일치, in-place 포인터 계약, weight 보존과 후보의 실제 2-warp codegen을 확인한다. 성능 측정과 연속 NVML 수집은 하지 않는다.

CPU에서 사용할 명령:

```sh
python3 -B experiments/current-two-physical-qualification/campaign.py --dry-run
python3 -B experiments/current-two-physical-qualification/test_lifecycle.py
python3 -B experiments/current-two-physical-qualification/test_campaign.py
```

`campaign-config.example.json`은 비활성 예시다. 검토 링크와 로컬 입력 경로, 새 원격 SOURCE_PIN 및 재결합 manifest를 채워 별도 설정 파일로 보존한다. `reviewed=false`와 `REPLACE` 항목은 실행을 거부한다. 기존 C 확장 파일의 경로는 알려져 있으나, 그 경로 자체가 새 후보 source identity에 대한 manifest 검증을 대신하지 않는다. 비밀번호·토큰·키는 설정에 넣지 않는다.

`--run`은 등록 검사를 가장 먼저 수행한다. 그 뒤 새 후보와 fixture의 Git 원본/현재 바이트, 실행기를 포함해 `contract.CONTROL_NAMES`에 나열한 전체 controller, SOURCE_PIN 원본 바이트, manifest/source identity, 기존 native 종료 증거, 최초 current-C 수치 실패 자료와 기존 8-warp final-round 후보의 16단위 양성 결과 및 matched-predecessor 감사를 확인한다. 기존 양성 결과의 SHA는 준비 권한을 위한 의존성 증거이며 새 후보의 수치 결과가 아니다. Mac의 검사는 Linux build gate를 통과한 실행 capability를 만들지 않는다.

활성화 이후의 명령 형태(이 문서를 작성하며 실행하지 않음):

```sh
python3 -B experiments/current-two-physical-qualification/campaign.py --config /ABSOLUTE/LOCAL/config.json --status
python3 -B experiments/current-two-physical-qualification/campaign.py --config /ABSOLUTE/LOCAL/config.json --pause
python3 -B experiments/current-two-physical-qualification/campaign.py --config /ABSOLUTE/LOCAL/config.json --resume
python3 -B experiments/current-two-physical-qualification/campaign.py --config /ABSOLUTE/LOCAL/config.json --run
```

`--status`, `--pause`, `--resume`은 로컬 전용이다. `--resume`은 정지 표시만 지우며 실행을 시작하지 않는다. 정지는 현재 단위의 종료·원자료 수집·검증·원자적 저장 후 적용된다. 원격에는 다음 단위를 실행할 반복문을 보내지 않으므로 Mac 연결이 끊겨도 다음 단위가 시작되지 않는다. 이미 시작한 한 단위에는 300초 내부 제한, 30초 supervisor 정리 여유, 별도 전송 제한이 적용된다.

한 번에 원격 public `cli.py qualify` 한 단위만 실행한다. `_worker` 직접 호출과 외부 `flock` 중첩은 금지한다. public supervisor는 기존 모든 RMSNorm 실행기와 같은 `${TMPDIR:-/tmp}/rmsnorm-vllm-${UID}.lock`을 프로세스 종료까지 유지한다. worker는 상속 lock FD와 실제 supervisor PID를 검증하고 Linux parent-death 보호를 설치한 뒤에만 runtime import에 접근한다. TERM/HUP/INT와 시간 초과에는 전체 worker process group을 종료·수거하고 마지막 checkpoint를 보존한다. checkpoint 이후의 GPU 호출 수를 0으로 추정하지 않는다.

호스트는 `traithon-h100`, lab은 `/root/Data/h100-vllm034-cu126/lab`, 주 환경은 `/root/Data/h100-vllm034-cu126/env`로 제한한다. 원격 입력/출력 경로는 Data 아래만 허용하며, `upstream_source`의 실제 root 소유 `/tmp/h100-vllm034-cu126/src/vllm` 한 경로만 예외다. 설정과 Git의 `rmsnorm.host`도 일치해야 한다. 환경은 검토된 primary Python/GCC13, CUDA prefix, `LD_LIBRARY_PATH=primary/lib`, 정확한 lab 한 곳의 process-local Git safe.directory를 사용한다. CUDA stubs, 추가 preload나 GPU mask를 삽입하지 않는다. TMPDIR을 보존해 공용 lock 위치를 바꾸지 않는다.

단위마다 request, public CLI stdout/stderr, 반환값, 닫힌 JSON, PTX/cubin/선택적 SASS·TTGIR를 보존한다. tar는 일반 파일의 안전한 상대경로만 허용하며 링크·중복·상위 경로와 크기 초과를 거부한다. 로컬에는 원본 SSH bytes와 반환값, 추출 파일, SHA와 수집 영수증을 남긴다. 실제 16회씩의 두 구현 호출·전체 fixture·환경·codegen·닫힌 supervisor를 검증한 rc 0/2만 수집 완료다. rc 2는 해당 단위의 전체 fixture 실패 자료로 보존하고 다음 단위를 시작하지 않는다. 같은 상태에서 재실행해도 음성 결과가 있으면 새 단위를 제출하지 않는다. rc 1·시간 초과·불분명한 전송은 진행을 중단한다.

재개는 config/pin/manifest/source/controller 바이트와 기존 완료 영수증·archive·아티팩트가 모두 같을 때만 허용한다. 실패·중간 상태·고아 canonical 파일·변경된 입력은 보존하고 자동 재시도를 거부한다. 자동 commit/push/PR은 하지 않는다. 테스트의 private 임시 파일과 합성 codegen은 CPU 동작 검증이며 실제 Linux 연동·빌드·GPU 검증 증거가 아니다.
