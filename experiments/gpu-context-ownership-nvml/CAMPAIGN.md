# GPU 컨텍스트 소유권 단일 진단

실행 등록 상태는 `plan.json`에 기록한다. 하나의 public supervisor가 공용 GPU lock을 보유하고, NVML 전용 observer worker가 24/48/72 GiB CUDA child 세 개를 순차 실행하는 단일 원자적 진단을 위한 수명주기를 제공한다. 각 child의 64 fill node × 64 graph replay 조건은 PLAN의 고정 진단 설계다. 실제 관측과 종료 증거는 별도의 결과 파일을 따른다.

CPU 확인:

```sh
python3 -B experiments/gpu-context-ownership-nvml/cli.py dryrun
python3 -B experiments/gpu-context-ownership-nvml/test_lifecycle.py
```

등록·source pin·선행 증거의 별도 검토가 끝난 뒤 public 진입 명령은 다음 한 건이다. 원격 반복 대기열이나 자동 재시도 조정기는 없다.

```sh
python3 -B experiments/gpu-context-ownership-nvml/cli.py qualify \
  --source-pin /ABSOLUTE/PUBLISHED/SOURCE_PIN.json \
  --output /ABSOLUTE/NEW/record.json
```

`source_pin`은 이 진단의 실제 실행 파일·계획을 공개 Git 원본과 결합한 핀이다. protocol의 CPU gate는 필수 이전 pilot 및 엄격한 7301 에너지 inconclusive 원자료의 공개 revision/hash도 확인한다. 그 필드가 임시 값이면 observer의 NVML 초기화와 child의 Torch import 전에 거부한다. public 입력이 과거 checkpoint를 가리키면 공용 lock 안에서 덮어쓰기와 재시도를 거부한다. `_worker`나 CUDA child 직접 호출은 실행 경로가 아니다.

공용 lock은 기존 RMSNorm 실행과 같은 `${TMPDIR:-/tmp}/rmsnorm-vllm-${UID}.lock`이다. 기존 검토된 `gpu_lock.py` 바이트를 유지한다. observer는 실제 public 부모 PID와 상속 FD를 검증하고 Linux parent-death 보호를 설정해야 한다. CUDA child 역시 observer PID·nonce·같은 FD·같은 process group을 확인하고 parent-death 보호와 race 재검사를 마친 후에만 Torch를 import한다. child-specific guard와 순차 child 관리 코드는 runtime/cuda_child의 소유 범위다.

public supervisor는 1200초 작업 제한 후 전체 observer process group을 종료하고, 최대 30초의 정리 구간 안에서 worker 및 인계받은 child를 회수한다. child별 제한은 300초다. observer가 살아 있는 동안은 그 observer가 child를 kill/wait하며, observer가 사라지면 살아 있는 Linux public supervisor가 subreaper로 자식을 인계받아 종료·회수한다. 정상 observer 종료 후 자식이 남아 있던 경우는 별도 lifecycle 실패로 기록하며 qualified로 바꾸지 않는다. 그룹이 비었음을 확인하기 전에는 닫힌 supervisor 영수증을 쓰지 않는다.

TERM/HUP/INT와 timeout은 부분 contexts·artifact·마지막 checkpoint를 보존한다. public supervisor 자체가 SIGKILL 등으로 사라지면 정상 종료 영수증을 추정하지 않으며, 상속 FD와 parent-death guard의 OS 수명주기를 따른다. 불명확한 종료를 GPU 호출 0회나 정상 완료로 바꾸지 않는다. root의 수동 검토 없이 반쪽 출력이나 새 output 경로로 진단을 자동 반복하지 않는다.

종료값은 qualified rc 0, 진단 inconclusive rc 3, source/runtime/lifecycle 오류 rc 1이다. inconclusive는 `gate_passed=false`와 명시적 이유 및 부분 원자료를 보존하며 멈춘다. 실제 observer/child PID와 wait status, NVML process attribution은 진단 데이터이지 에너지 절감·처리량·물리적 메모리 원인에 관한 결과가 아니다. 완료 원본 JSON과 모든 context 파일·stdout/stderr를 함께 보존한 뒤 별도 offline report가 검증해야 한다.

테스트는 private 임시 lock/checkpoint와 CPU 프로세스만 사용한다. Linux subreaper mock은 실제 Linux 실행 증거가 아니다. 별도 Linux CPU 전용 adoption/reaping 테스트는 Linux에서만 실행되며, GPU 작업을 포함하지 않는다. 실제 Linux/CUDA 통합 검증과 source pin 공개·등록·실행은 root의 별도 단계다. 이 코드는 Git 변경이나 SSH 전송을 수행하지 않는다.

이 v2는 빈 이름을 원본 그대로 보존하고 typeC·유일 PID·메모리 범위·생성/작업/종료 대응을 검사한다. 이름 기반 MPS 배제는 빈 이름에서 확인할 수 없으며 일반 PID 대응으로 해석하지 않는다. 이전 실패 원자료는 변경하지 않는다.
