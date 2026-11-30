# 로컬 단위 작업 조정기 — 비활성 준비 코드

`campaign.py`는 측정 코드가 아닌 Mac용 표준 라이브러리 조정기다. 현재 계획은 `registered=false`이며, 이 조정기로 SSH 또는 GPU 작업을 실행하지 않았다. 단위 순서·전송·수집 판정·재개를 제어하므로 조정기까지 포함한 **여덟 제어 파일**을 동결·소스 핀 대상으로 삼는다. 별도 이슈·계획 동결·소스 핀·실제 빌드 증거와 이 조정기의 검토가 완료되어야 활성화할 수 있다.

로컬 확인:

```sh
python3 -B experiments/current-vllm-qualification/campaign.py --dry-run
python3 -B experiments/current-vllm-qualification/test_campaign.py
```

초안은 4개 행 수 × 2개 시드, 총 8개 단위를 제안한다. 단위마다 8개 fixture를 두 번 비교하므로 구현별 16회, 전체 구현별 128회(두 구현 합계 256회) 호출이다. 수치 불일치는 전체 fixture 자료를 보존하고 다음 단위로 진행한다. 성능 측정은 없다.

`campaign-config.example.json`을 별도 로컬 파일로 복사한 뒤 실제 경로와 검토 링크를 지정해야 한다. 예시의 `reviewed=false`와 모든 `REPLACE` 항목은 실행을 거부한다. 로컬 입력/상태/출력은 이 checkout 내부의 절대 경로여야 한다. SSH 별칭과 `git config rmsnorm.host`는 모두 `traithon-h100`이어야 한다. 비밀번호·토큰·개인 키를 설정 파일에 넣지 않는다. 원격 lab과 주 환경은 고정되어 있으며, CUDA prefix는 실제 빌드와 함께 검토한 값을 명시한다. 로컬 manifest와 pin은 원격 파일의 **동일한 원본 바이트** 사본이어야 한다. source identity는 `check-source`의 전체 JSON 또는 내부 `source_identity` 객체 파일을 사용할 수 있다.

원격 경로는 Data 아래로 제한하되 `upstream_source`만 실제 root 소유 로컬 디스크 checkout인 **`/tmp/h100-vllm034-cu126/src/vllm`** 한 경로를 예외로 허용한다. 다른 `/tmp` 경로나 다른 필드의 `/tmp` 경로는 거부한다. 설치 후 이 동일한 source 경로의 정당한 ignored CMake 산출물을 별도로 보존·제거하고 원본 소스 검사를 수행해야 한다. 별도 pristine source를 대신 검사하여 실제 빌드 checkout의 검사를 우회하지 않는다.

등록 후 사용 명령 형태(현재 실행하지 않음):

```sh
python3 -B experiments/current-vllm-qualification/campaign.py --config /ABSOLUTE/LOCAL/config.json --status
python3 -B experiments/current-vllm-qualification/campaign.py --config /ABSOLUTE/LOCAL/config.json --pause
python3 -B experiments/current-vllm-qualification/campaign.py --config /ABSOLUTE/LOCAL/config.json --resume
python3 -B experiments/current-vllm-qualification/campaign.py --config /ABSOLUTE/LOCAL/config.json --run
```

`--status`, `--pause`, `--resume`은 로컬 상태만 읽거나 변경한다. `--resume`은 일시정지 표시만 지우며 실행을 시작하지 않는다. 현재 단위가 시작되었다면 `--pause`는 그 단위의 수집·검증·원자적 저장을 마친 다음 적용된다. Mac이 끊기면 원격에 다음 단위를 실행할 반복문이 없으므로 다음 작업은 시작되지 않는다. 이미 시작한 한 단위는 원격 public supervisor의 유한 실행/종료 절차를 따른다.

`--run`은 등록 여부를 가장 먼저 검사한다. 그 뒤 exact pin/manifest/source identity, 조정기를 포함한 여덟 controller의 Git 원본/현재 바이트, 후보/fixture 원본, 선행 native 결과의 실제 종료 증거와 호스트 설정을 확인한다. 첫 SSH 전부터 조정기가 동결 원본·핀과 일치해야 한다. Mac의 검사는 Linux 바이너리를 검증했다는 capability를 만들지 않는다. 원격 **public `cli.py qualify`**가 실제 source/build/frozen gate와 공용 GPU lock을 다시 검사한다. 외부 `flock`을 덧씌우거나 `_worker`를 직접 호출하지 않는다. 구형 `rmsnorm.setup`을 읽거나 vLLM 전체 Python package를 불러오지 않는다.

설정의 `runtime_environment`에 primary Python/GCC13, CUDA prefix와 PATH를 명시하고 검토해야 한다. `LD_LIBRARY_PATH`는 **primary/lib만** 허용하여 Conda libstdc++를 제공하며, CUDA stubs나 CUDA prefix 전체 라이브러리를 Torch pip NVIDIA 라이브러리보다 앞에 추가하지 않는다. 설정에 없는 기본 환경 변경은 하지 않는다. 원격 public supervisor에 실제 전달한 환경은 transport 영수증에 보존한다. private worker는 이 환경에 public CLI가 설정한 공용 lock FD/부모 PID만 추가해서 상속한다. HOME·언어 설정·TMPDIR만 SSH 환경에서 보존하며, TMPDIR을 유지하여 기존 공용 GPU lock 경로를 바꾸지 않는다.

Data의 lab checkout은 NFS 소유권 때문에 Git의 보호 검사를 통과하려면 해당 프로세스에 한정한 예외가 필요하다. 검토 환경에 `GIT_CONFIG_COUNT=1`, `GIT_CONFIG_KEY_0=safe.directory`, `GIT_CONFIG_VALUE_0=/root/Data/h100-vllm034-cu126/lab`을 정확히 지정한다. 이 값도 request와 실제 supervisor 환경 영수증에 묶이며, 누락·다른 lab·와일드카드는 거부한다. 전역 Git 설정은 바꾸지 않는다. root 소유 `/tmp` source는 별도 safelist 예외가 필요 없다.

단위별로 원격 public CLI stdout/stderr, returncode, 실제 JSON, 관찰된 모든 PTX/cubin/선택적 SASS·TTGIR 파일을 보존한다. tar는 크기를 제한하고 상대경로의 일반 파일만 읽으며 링크·중복·상위 경로를 거부한다. 로컬 원본 SSH archive/stderr/returncode, 추출 파일, 수집 영수증을 남긴다. 완전한 두 출력 비교·호출 수·바이너리·소스/환경 식별·`supervisor_closed=true`를 검증한 rc 0과 rc 2만 수집 완료로 인정한다. rc 2는 **완전한 수치 실패 자료**이며 통과 결과가 아니다. rc 1, 시간 초과, 불명확한 원격 진행 상태는 다음 단위를 시작하지 않는다.

재개는 config/pin/manifest/과학 소스/조정기 바이트가 동일하고, 완료 영수증·원본 archive·모든 산출물을 다시 검증할 때만 가능하다. 중간 종료·오류·고아 파일·변경된 입력은 보존하고 재실행을 거부한다. 수동 검토 없이 기록을 지워 재시도하지 않는다. 상태 출력은 로컬 영수증 요약이며 원격 점유율이나 새 과학 검증을 의미하지 않는다. 자동 Git commit/push/PR 작업은 없다.

CPU 테스트는 private `TemporaryDirectory`의 명시적인 가상 자료를 사용한다. 등록 검사 이후 경로는 테스트 안에서만 대체하며 실제 등록·빌드·GPU 성공 증거가 아니다. SSH/실제 supervisor/원격 tar 연동은 아직 실행하지 않았다.
