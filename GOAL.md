# 커널 최적화 GOAL

**H100에서 LLM 추론에 쓰이는 커널을 하나씩 개선하고, 다음 실험은 직전 실측 결과로 결정한다.** 한 실험이 끝나면 결과를 공개하고 후속 가설을 하나 선택한다. 연구 주제에는 종료 횟수를 두지 않는다. GPU 사용은 저장·재개할 수 있는 작은 작업으로 나눈다.

## 현재 인계 상태

| 실험 | 상태 | 근거와 결정 |
| --- | --- | --- |
| 빈 이름을 명시한 CUDA 수명주기 대응 | 종료 ·판정불가 | 첫24GiB의 사전 단일 프로세스3표본은 통과했고 고정 작업을 시작했다. 부하 중 XML 조회5초 timeout으로 자식을 종료·회수했다.38개 유효 활성 표본의 사용률 중앙값100%, 최대VRAM25.22GiB이며 완료된4096-fill 구간은 확인하지 못했다. 다음 별도 버전은 전체 CLI XML 대신 직접 NVML 목록 API의 ABI·기능을 먼저 검토한다. [원자료·한계](results/gpu-context-ownership-v2/OBSERVATIONS.md) · [PR99](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/99) |
| 장치 프로세스와 CUDA 수명주기의 대응 | 종료 ·판정불가 | 첫24GiB 자식의 초기화와64노드 그래프 준비 후 XML의 빈 process_name을 엄격한 파서가 거부해rc3으로 닫혔다. 주4096회 fill 구간과48/72GiB는 시작하지 않았다. 자식 종료·회수와 원본 응답을 보존했다. 다음 별도 버전은 이름 누락을 명시적으로 기록하면서 생성·알려진 메모리·고정 작업·종료의 대응을 검증한다. [관측·한계](results/gpu-context-ownership/OBSERVATIONS.md) · [PR97](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/97) |
| 풀1의 누적 에너지 카운터 비교 | 종료 ·본측정 판정불가 | 실제 H100 파일럿은 정확도22회와field83 증가를 통과해B=78을 고정했다. 첫7301단위는 작업PID와장치보고PID의 동일성을 입증하지 못해rc3으로 닫혔으며, 주 비교 재생은 수행하지 않았다. 나머지5시드는 시작하지 않았다. 에너지절감·처리량 기준은 평가하지 못했고 원자료와 엄격한 검사를 유지한다. 다음 가설은 독립 CUDA 작업의 생성·알려진 할당·종료를 유일한 장치 프로세스 행이 따라가는지 별도 등록해 확인하는 것이다. [관측·한계](results/current-four-energy-p1/OBSERVATIONS.md) · [전체 원자료 감사](results/current-four-energy-p1/REPORT.md) · [PR95](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/95) |
| 물리4워프 후보와 현재 C++의72GiB 처리량 | 완료 ·18/18 | 새 시드6개·버퍼조건3개·72측정구간의 두 출력 검사를 모두 통과했다. 후보의 호스트 처리량 중앙값은 풀1/64/1152에서 각각+0.03%/−1.02%/−1.08%이며+5% 채택선에 못 미쳐 기존 C++를 유지한다. CUDA 이벤트36.63분, NVML2152표본 사용률 중앙값100%, 최대VRAM73.38GiB를 기록했다. 센서 누락과 시드별 두 시간계를 보존했고, 이전8워프 연구와의 차이를 워프 수 단독 효과로 해석하지 않는다. 다음 조건부 가설은 처리량이 유사한 풀1에서 누적 에너지 카운터를 직접 비교하는 것이다. 새 계획·계측 검토·소스 핀·파일럿 검증 전에는 실행하지 않는다. [결과·원자료](results/four-physical-c-buffer-pipeline/REPORT.md) · [전체 시드 그림](results/four-physical-c-buffer-pipeline/figures/four-physical-c-buffer-pipeline-gains.png) · [중단·재개](experiments/four-physical-c-buffer-pipeline/CAMPAIGN.md) · [PR93](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/93) |
| 물리4워프와 마지막 BF16 반올림의 현재 C++ 호환성 | 완료 ·16/16 | 기존 합산 순서를 유지하도록 구성한4워프 후보가 두 출력의 모든 비트 검사를 통과했다. 시드6500/6501 입력64묶음과 C++ 기준 출력128쌍, 후보 출력128쌍도 이전8워프 자료와 일치했다. 새 시드6900/6901도 통과했다. 실제 컴파일은4워프·56레지스터·스필0이며 성능은 별도72GiB 계획에서 측정한다. [원자료·검증](results/current-four-physical-qualification/REPORT.md) · [PR91](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/91) · [후속계획92](https://github.com/hyscodebase/h100-rmsnorm-lab/issues/92) |
| 현재 C++와 72 GiB 버퍼 복원·정규화 처리량 | 완료 · 18/18 | 새 시드6개·버퍼조건3개·72측정구간을 모두 수집했다. 두 출력 검사는 전부 통과했지만 후보의 호스트 처리량 중앙값은 풀1/64/1152에서 C++ 대비 각각2.96%/1.89%/2.05% 낮아 기준 C++를 유지한다. CUDA 이벤트 누계36.92분, NVML2162표본 사용률 중앙값100%, 최대VRAM73.38GiB다. 센서 간격 누락을 별도 감사에 보존했다. 다음 후보는 물리4워프의 정확성 검증이며 성능은 통과 후 별도 등록한다. [결과·원자료](results/current-c-buffer-pipeline/REPORT.md) · [전체 시드 그림](results/current-c-buffer-pipeline/figures/current-c-buffer-pipeline-gains.png) · [PR89](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/89) · [후속 PR91](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/91) |
| 현재 C++와 정규화 반올림 경계 대조 | 완료 · 16/16 | 중간 BF16 변환만 제거한 후보가 기존 입력과 새 입력 모두에서 두 출력의 비트 검사를 통과했다. 구현별 256회 호출, 첫 비교 128건과 재검사 128건을 저장했다. 이전 입력 해시 64건과 C++ 기준 출력 해시 128쌍도 일치했다. 현재 버전 속도는 아직 측정하지 않았다. 다음 별도 계획은 입력을 매번 복원하며 약 72 GiB를 할당한 버퍼 풀의 처리량을 비교하는 것이다. [결과·원자료·검증](results/current-vllm-rounding-ablation/REPORT.md) · [전후 그림](results/current-vllm-rounding-ablation/figures/rounding-ablation.png) · [PR87](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/87) |
| 최근 vLLM C++ 연산자의 비트 호환성 | 수집 완료 · 8/8 부적합 | 원본 v0.34.0 전체 확장 빌드·설치와 9,108개 소스 검사를 통과했다. 실제 드라이버를 확인한 H100 실행 8건에서 구현별 128회 호출을 마쳤다. 첫 비교의 정규화 출력 40,228,532개 원소에서 비트가 달랐고 잔차는 전부 일치했다. 64개 입력 조건의 재검사 출력 해시도 같았다. 현재 버전 속도는 측정하지 않았다. 기존 후보의 중간 BF16 반올림과 현재 C++의 마지막 반올림 차이를 다음 별도 실험에서 검증한다. [결과·원자료](results/current-vllm-qualification/REPORT.md) · [빌드·실패 기록](results/current-vllm-qualification/STATUS.md) · [PR85](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/85) |
| 구간 전체 CPU로 대기 방식과 재생 묶음 확인 | 완료 · 16/16 | 네 조합을 새 시드 6401~6404에서 모두 비교했고 정확도 검증 4건과 성능 16건을 저장했다. 3,328행에서 8회 묶음·차단 대기는 기본 32회 묶음 대비 전체 수집 구간의 스레드 CPU/행을 백엔드별 중앙값 기준 98.21~98.28% 줄였다. 네 시드·두 백엔드의 모든 비교에서 호스트·CUDA 처리량 99%를 유지했다. 64개 측정 구간의 CUDA 이벤트 누계는 65.17분, 자원 표본 사용률 중앙값은 100%, 최대 VRAM은 71.48 GiB였다. 실제 호출 경로를 유지하며 구간 경계만 계측했고, 드라이버 원인은 미확정이다. 다음 가설은 최근 vLLM C++ 원본 연산자와도 기존 후보의 비트 호환성이 유지되는지이다. [결과·원자료](results/wait-replay-factorial/REPORT.md) · [네 시드 그림](results/wait-replay-factorial/figures/wait-replay-factorial.png) · [등록 계획](experiments/wait-replay-factorial/PLAN.md) · [검토 PR](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/83) |
| CPU 차단 대기에서 그래프 재생 묶음 비교 | 완료 · 18/18 | 새 정확도 검증 6건과 성능 실행 18건, 측정 호출 11,032개를 저장했다. 3,328행에서는 1회·8회 묶음 모두 세 시드·두 백엔드의 기준을 통과했다. 8회 묶음의 계측 burst CPU/행은 32회 대비 백엔드별 중앙값 기준 97.78~97.92% 줄었고 모든 비교에서 호스트·CUDA 처리량 99%를 유지했다. 1,536행의 두 후보는 CPU 기준에 못 미쳤고 1회 융합 경로의 호스트 처리량도 기준에 못 미쳤다. 구간 72개에서 CUDA 이벤트 29.11분, GPU 표본 중앙값 100%, 최대 VRAM 71.48 GiB였다. 다음 실험은 전체 수집 구간의 CPU와 기본 대기까지 포함한 직접 비교다. [결과·원자료](results/replay-strategy/REPORT.md) · [세 시드 그림](results/replay-strategy/figures/replay-strategy-ratios.png) · [검토 PR](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/81) |
| CUDA 이벤트의 기본 대기와 차단 대기 비교 | 완료 · 20/20 | 두 입력에서 다섯 시드씩 비교했고 네 정확도 검증과 계측 호출 1,009개를 저장했다. 1,536행의 계측 burst CPU/행은 백엔드별 중앙값 기준 99.45~99.46% 줄어 기준을 통과했다. 3,328행은 약 24.84% 절감으로 50% 기준에 못 미쳤다. 모든 시드·백엔드에서 CUDA 처리량 99%를 유지했다. 측정 80구간의 CUDA 이벤트 시간은 32.54분, GPU 표본 사용률 중앙값은 100%, 최대 VRAM은 71.48 GiB였다. 검증기 수정 전후 출처와 원자료 복구·시간 차이를 보관했다. 다음 가설은 재생 묶음을 줄이면 큰 입력에서도 CPU 사용을 줄이며 처리량을 유지할 수 있는지이다. [결과·원자료·검증 명령](results/event-wait-policy/REPORT.md) · [다섯 시드 그림](results/event-wait-policy/figures/event-wait-policy-ratios.png) · [검토 PR](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/79) |
| 시간 계측의 미완료 세 조건 재개 | 완료 · 3/3 | 사용자 중단 요청 전까지 이어 실행하는 범위에서 남은 세 조건을 수집했다. 두 수집을 합치면 등록한 성능 조건 8건과 모드 비교 4쌍이 모두 있다. 새 세 실행의 CUDA 이벤트 시간은 4.92분, 관측 최대 VRAM은 71.48 GiB였다. 넓은 출력 입력의 비교는 두 수집 사이 약 7,156초의 시작 시각 차이를 포함한다. 다음 실험은 이벤트의 기본 대기와 CPU 차단 대기를 같은 계측 조건에서 비교하며, CPU/행 50% 감소와 CUDA 처리량 99% 유지를 다섯 새 시드에서 조사한다. [완성된 비교·출처·원자료](results/timing-continuation/REPORT.md) · [재개 이슈](https://github.com/hyscodebase/h100-rmsnorm-lab/issues/76) · [대기 방식 이슈](https://github.com/hyscodebase/h100-rmsnorm-lab/issues/77) |
| 호스트·CUDA 시간 차이의 구간 계측 | 22시 한도 수집 종료 · 5/8 | 모드별 정확도 검증 6건, 성능 실행 5건, 측정 호출 172개를 저장했다. 1,536×4,096의 두 시드에서 기존·계측 모드를 모두 비교했고, 큰 시간 차이가 동기화 호출 안에서 관측됐다. 원인은 미확정이다. 마지막 GPU 실행은 21:50:18에 끝났고 결과 수신 후 실행기는 21:56:57에 다음 작업을 보류했다. 1,536×12,288의 기존 모드와 3,328×4,096의 두 모드는 미측정 상태로 남겼다. 다음 가설은 동기화 중 스레드 실행·스케줄 대기를 추가 관측하면 시간 차이의 원인을 좁힐 수 있는지이다. [결과·누락 조건·원자료](results/timing-diagnostic/REPORT.md) · [등록 이슈](https://github.com/hyscodebase/h100-rmsnorm-lab/issues/74) · [검토 PR](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/75) |
| 같은 입력·바이너리의 다음날 재현성 | 추가 수집 종료 · 30/30 | 11월 30일 두 시간 한도 안에 여섯 입력의 정확도 검증과 기존 다섯 시드의 비교 30건을 마쳤다. 측정 구간은 120개, CUDA 이벤트 시간은 48.36분, 관측 최대 VRAM은 71.48 GiB였다. 일부 큰 입력의 호스트 시간 기준 이득은 날짜·실행 순서에 따라 크게 달랐다. CUDA 이벤트 시간과의 차이를 사후 분석으로 함께 기록했다. 다음 가설은 같은 입력에서 호스트·드라이버 대기 구간을 직접 계측하면 이 시간 차이를 설명할 수 있는지이다. [결과·원자료·검증 명령](results/cross-day-repeat/REPORT.md) · [실험 등록](https://github.com/hyscodebase/h100-rmsnorm-lab/issues/72) · [검토 PR](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/73) |
| RMSNorm 워프 수 | 완료 | 1×4096에서 8워프가 컴파일된 PyTorch보다 약 14% 빨랐다. 1024×8192에서의 비교를 후속 실험으로 선택했다. [첫 측정](results/h100.json) · [재측정](results/h100-repeat.json) |
| 프로그램당 1·2·4행 처리 | 완료 | 정확도 60건을 통과했다. 1024×8192에서는 새 설정이 두 기준을 모두 5% 앞서지 못해 기존 1행 구현을 유지했다. [실험 보고서](results/row-tiles/REPORT.md) |
| 은닉 차원에 따른 2행 타일의 손익 | 완료 | 1024×4104에서만 2행·4워프가 두 시드에서 두 기준을 5% 이상 앞섰다. 이 입력에 해당 설정을 권장한다. [결과와 원시 기록](results/width-sweep/REPORT.md) · [리뷰 PR](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/2) |
| 프리필 BF16 행렬곱의 지속 처리량 | 완료 | 20구간에서 총 902.18초를 측정했다. 16,384행의 처리량 중앙값은 682.19 TFLOP/s였다. 사용률 표본이 충분한 구간은 8개였고, 다섯 시드 중 네 개에서 지속 부하를 확인한 입력 크기는 없었다. [결과와 자원 사용 그래프](experiments/prefill-gemm/REPORT.md) |
| 프리필 중 GPU 사용률의 관측 공백 | 완료 | 직접 NVML 6/6, CLI 3/6에서 관측 기준 충족. 시드별 처리량 비율 중앙값은 0.99873이다. 같은 장치와 부하에는 직접 NVML을 채택했다. [결과](experiments/observer/REPORT.md) · [설계와 채택 기준](experiments/prefill-gemm/NEXT.md) · [계측 실행기](experiments/observer/README.md) · [후속 이슈](https://github.com/hyscodebase/h100-rmsnorm-lab/issues/5) |
| 잔차 덧셈과 RMSNorm 융합 | 완료 | 12/12회에서 Triton은 두 출력의 정확도 검사를 통과했다. 목표 세 시드에서 10.068–10.113 µs였고, 컴파일 비교군 48건은 분모 반올림 검사에서 탈락했다. [실험 보고서](experiments/rmsnorm-residual/REPORT.md) |
| 컴파일 중간값의 정밀도 설정 | 완료 | 새 시드와 독립 프로세스로 설정이 실제 켜지고 꺼졌음을 확인했다. 두 경우 모두 같은 분모 검사 불일치가 재현됐다. 시드 105에서 BF16 저장 경계를 명시한 2단계 컴파일 기준과 비트 반올림을 명시한 단일 그래프의 정확도를 먼저 대조한다. [다음 실험 계획](experiments/rmsnorm-residual/materialized/PLAN.md) [원시 기록](experiments/rmsnorm-residual/precision/checkpoint.json) |
| 정확도가 일치하는 컴파일 기준선과 비교 | 완료 | 새 컴파일 기준 두 종류가 정확도 검사를 통과했다. 1024×4096에서 Triton은 가장 빠른 컴파일 모드보다 세 시드에서 각각 23.44%, 23.83%, 23.56% 낮은 지연시간으로 5% 기준을 통과했다. [결과와 재현 명령](experiments/rmsnorm-residual/materialized/REPORT.md) |
| vLLM과 동일한 제자리 연산 비교 | 정확도 단계 완료 | 공식 vLLM 커널과 Triton이 상쇄 입력 419만 개를 비트 단위로 동일하게 출력했다. FP64 사전 기준은 BF16 반올림 경계의 10개 원소에서 두 구현 모두 충족하지 못해 속도 측정을 보류했다. [재현 데이터와 다음 검증](experiments/rmsnorm-residual/vllm/REPORT.md) |
| vLLM의 FP32 누산과 BF16 경계 검증 | 완료 | 새 시드 113은 통과했다. 114–116에서는 허용 범위 끝의 인접 BF16 값에서 구현 간 비트가 갈려 각 시드의 판정 기준을 통과하지 못했다. 시드 114의 탈락 47개를 재현했다. [원시 결과](experiments/rmsnorm-residual/vllm/REPORT.md) |
| vLLM에 맞춘 FP32 합산 순서 | 완료 | 이전 47개 차이를 해소했다. 다섯 시드에서 비교한 약 5.70억 개의 결과가 비트 단위로 일치했다. 세 타이밍 시드에서 지연시간은 vLLM보다 7.37~7.82% 높았다. [보고서](experiments/rmsnorm-residual/vllm/GROUPED_REPORT.md) |
| 동일한 합산 순서의 워프 셔플 구현 | 완료 | 비트 일치를 유지하면서 공유 메모리 읽기 명령이 128개에서 2개로 줄었다. vLLM 대비 세 시드에서 지연시간이 7.43~7.58% 줄어 5% 기준을 통과했다. [결과와 그래프](experiments/rmsnorm-residual/vllm/SHUFFLE_REPORT.md) |
| 256행 경계와 다른 크기에서 재검증 | 완료 | 256·512·2048행에서 비트가 일치했다. 256행은 12.02~12.18%, 512행은 10.38~10.51% 빨랐다. 2048행은 4.892~4.997%였다. 128행은 모든 타이밍 시드에서 정확도 기준에 탈락했다. [실험 보고서와 원시 기록](experiments/rmsnorm-residual/vllm/TRANSFER_REPORT.md) |
| 128행에서 vLLM의 FP32 합산 순서 재현 | 완료 | 예전 비트 차이 238개를 재현한 뒤 모두 해소했다. 일곱 체크포인트에서 약 1.47억 개 결과가 비트 단위로 일치했다. 지연시간은 1.044~1.147% 줄어 5% 기준에는 못 미쳤다. [결과와 원시 기록](experiments/rmsnorm-residual/vllm/SMALL_ROWS_REPORT.md) |
| 128행에서 물리 워프 16개에 벡터 분산 | 완료 | 세 독립 시드에서 출력 비트를 맞춘 상태로 지연시간이 vLLM 대비 15.834~15.985%, 기존 8워프 대비 15.010~15.158% 줄었다. 컴파일러가 생성한 중복 합산을 고정 레이아웃으로 해소했다. [세 구현의 실측과 재현](experiments/rmsnorm-residual/vllm/SMALL_ROWS_16W_REPORT.md) |
| 128행을 8개 CUDA 스트림에서 연속 처리 | 완료 | 162.355초에 65.72억 행을 반복 처리했다. 16워프 처리량은 vLLM 대비 6.718~7.405% 높았고 8워프와는 −0.578~+0.040% 차이였다. NVML 사용률 중앙값은 9개 조합 모두 100%였고, 7개가 관측 범위 기준을 통과했다. [실측과 자원 기록](experiments/rmsnorm-residual/vllm/SUSTAINED_128_REPORT.md) |
| 8개 스트림의 입력 복사와 커널 실행 시간 분리 | 완료 | 연산만 계측해도 16워프는 8워프 대비 0.003~0.103% 높아 5% 기준에는 못 미쳤다. Triton의 복사는 분리된 CUDA 시간의 52.23~52.46%였다. [원시 이벤트와 실측](experiments/rmsnorm-residual/vllm/COPY_SPLIT_REPORT.md) |
| 원본을 보존하며 출력 버퍼에 직접 쓰기 | 완료 | 8스트림에서 두 출력의 비트를 맞추고 원본을 보존했다. 직접 출력 처리량은 세 시드에서 초당 8,557만~8,646만 행으로 가장 빠른 기준선의 2.059~2.080배였다. [실측·자원 기록](experiments/rmsnorm-residual/vllm/SUSTAINED_OUT_OF_PLACE_REPORT.md) |
| 복사 없는 두 커널과 융합 커널 비교 | 완료 | 128×4096에서 두 출력의 비트를 맞추고 원본을 보존했다. 융합은 두 커널 기준보다 세 독립 시드에서 15.125%, 21.429%, 16.547% 높은 처리량을 기록해 5%를 모두 넘었다. [실측·자원 기록](experiments/rmsnorm-residual/vllm/COPY_FREE_FUSION_REPORT.md) · [리뷰 PR](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/29) |
| 255행에서 복사 없는 융합 이득 재검증 | 완료 | 128행과 같은 바이너리로 두 출력을 비트 단위로 맞췄다. 융합 처리량은 복사 없는 두 커널보다 세 시드에서 각각 12.766%, 14.026%, 12.809% 높았다. [실측·자원 기록](experiments/rmsnorm-residual/vllm/COPY_FREE_ROWS_255_REPORT.md) · [리뷰 PR](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/31) |
| 256행에서 vLLM의 합산 순서가 바뀐 뒤 비교 | 완료 | 기존 16워프는 정규화 결과 1,161개에서 비트가 달랐다. 새 8워프의 두 출력은 모두 일치했고, 융합 처리량은 복사 없는 두 커널보다 세 시드에서 12.381~12.485% 높았다. [실측·자원 기록](experiments/rmsnorm-residual/vllm/COPY_FREE_ROWS_256_REPORT.md) · [리뷰 PR](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/33) |
| 512행에서 8워프 융합 이득 재검증 | 완료 | 256행과 같은 바이너리로 두 출력을 비트 단위로 맞췄다. 복사 없는 두 커널 대비 융합 처리량은 독립 시드 세 개에서 19.741~19.759% 높았다. [실측·자원 기록](experiments/rmsnorm-residual/vllm/COPY_FREE_ROWS_512_REPORT.md) · [리뷰 PR](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/35) |
| 512행에서 DRAM과 L2 트래픽 비교 | 호스트 권한 대기 | 시드 165에서 Nsight Compute의 범위 계측이 `ERR_NVGPUCTRPERM`으로 중단됐다. 두 시도의 원시 오류와 자원 표본을 보존했다. [검증 기록](experiments/rmsnorm-residual/vllm/COPY_FREE_MEMORY_512_QUALIFICATION.md) · [측정 이슈](https://github.com/hyscodebase/h100-rmsnorm-lab/issues/36) |
| 512행에서 잔차 생성과 정규화 사이의 실행 간격 비교 | 완료 | 같은 64개 커널을 쌍마다 이어 실행하면 덧셈을 먼저 모아서 실행할 때보다 세 시드에서 3.176~3.262% 높았다. 두 출력은 일치했고 5% 기준에는 못 미쳤다. [실측·자원 기록](experiments/rmsnorm-residual/vllm/SPLIT_SCHEDULE_512_REPORT.md) · [리뷰 PR](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/39) |
| 512행의 복사 없는 덧셈 타일 크기 최적화 | 완료 | 8,192원소 타일은 세 독립 시드에서 2,048원소보다 0.438~0.453% 빨라 5% 채택 기준에는 못 미쳤다. 융합은 더 빠른 분리 구현보다 19.206~19.230% 높은 처리량을 보였으며 두 BF16 출력이 일치했다. [실측·자원 기록](experiments/rmsnorm-residual/vllm/SPLIT_ADD_TILES_512_REPORT.md) · [리뷰 PR](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/41) |
| 512행에서 두 BF16 프로젝션 사이의 융합 이득 | 완료 | 융합으로 체인 처리량이 1.256~1.359% 높아 세 독립 시드에서 1% 기준을 통과했다. 두 프로젝션과 잔차·정규화 출력의 비트가 모두 일치했다. [실측·자원 기록](experiments/rmsnorm-residual/vllm/PROJECTION_CHAIN_512_REPORT.md) · [리뷰 PR](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/43) |
| 두 번째 BF16 프로젝션의 너비를 늘렸을 때 융합 이득 | 완료 | 12,288열에서 세 독립 시드의 융합 이득이 0.362~0.536%로 1% 기준에 못 미쳤다. 네 출력의 비트가 모두 일치했다. [실측·자원 기록](experiments/rmsnorm-residual/vllm/PROJECTION_TAIL_12288_REPORT.md) · [리뷰 PR](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/45) |
| 두 번째 BF16 프로젝션이 6,144열일 때 융합 이득 | 완료 | 체인 처리량이 0.911~1.034% 높았다. 네 출력은 모든 시드에서 일치했고 한 시드만 1%를 넘었다. [실측·자원 기록](experiments/rmsnorm-residual/vllm/PROJECTION_TAIL_6144_REPORT.md) · [리뷰 PR](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/47) |
| 같은 입력 시드에서 하류 투영 폭과 RMSNorm 융합 이득 비교 | 5시간 수집 종료 | 기존 아홉 조건을 재측정하고 신규 폭·시드 57건을 수집했다. 폭 4,096과 12,288 사이의 융합 이득 차이는 완결 시드 9개에서 중앙값 +0.871%p였고, 이 중 9개에서 양수였다. 여섯 폭 중 3개를 측정한 시드 4210도 원본에 포함했다. 당시 남은 첫 등록 단위는 `paired-w12288-s4210`이었다. [원자료·시간별 자원 사용량](results/projection-paired/SESSION.md) · [누적 PDF](output/pdf/H100_RMSNorm_연구누적기록.pdf) · [검토 PR](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/69) |
| 배치 크기와 H100 메모리 점유율에 따른 융합 이득 | 2시간 후속 수집 종료 | 기존 폭 비교는 완결 시드 10개에서 차이의 중앙값 +0.866%p였다. 새 배치 비교 32건을 저장했다. 여섯 조건을 마친 시드는 5개이며, 큰 배치에서 초당 처리 행 수는 512행 대비 융합 구현 기준으로 폭 4,096에서 +11.24%, 폭 12,288에서 +9.90%였다. 기록상 다음 조건은 시드 6106·512행·출력 폭 4,096이다. [실측·자원 사용량](results/vram-scaling/REPORT.md) · [재검증 ZIP](results/vram-scaling/session-data.zip) · [리뷰 PR](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/70) |
| 기존 합산 순서를 유지한 4개 물리 워프 | 완료 | 두 BF16 출력이 일치했다. 세 독립 시드에서 처리량은 0.032~0.090% 낮았고, 관측 전력 중앙값은 10.07~11.56W 낮았다. [실측·컴파일·자원 기록](experiments/rmsnorm-residual/vllm/FOUR_PHYSICAL_WARPS_512_REPORT.md) · [리뷰 PR](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/49) |
| 같은 수의 행을 처리할 때 4워프와 8워프의 에너지 비교 | 완료 | 누적 카운터 구간의 행당 에너지는 0.844~2.183% 줄었다. 두 시드에서만 1.5%를 넘었고 조회 경계 여유가 최대 2.274초였다. [측정·민감도 분석](experiments/rmsnorm-residual/vllm/FOUR_WARP_ENERGY_512_REPORT.md) · [리뷰 PR](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/51) |
| 에너지 카운터 경계를 50ms 이내로 제한 | 완료 | 두 완전한 시드에서 행당 에너지가 2.237~2.244% 줄었다. 시드 199는 조회 지연으로 한 쌍만 채택됐다. [실측·지연 분석](experiments/rmsnorm-residual/vllm/ENERGY_COUNTER_BOUNDARIES_512_REPORT.md) · [리뷰 PR](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/53) |
| NVML 표본 시각으로 에너지 작업 구간 검증 | 완료 | 시작 조회 지연이 있었던 세 구간의 표본 경계가 8ms 이내였다. 두 순서가 모두 유효한 시드에서 행당 에너지는 1.360~1.779% 줄었다. 한 시드만 1.5% 기준을 넘었고, 시드 202는 한 쌍만 채택됐다. [실측과 자원 기록](experiments/rmsnorm-residual/vllm/TIMESTAMPED_NVML_ENERGY_512_REPORT.md) · [리뷰 PR](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/55) |
| 고정 작업량을 8배 늘려 에너지 경계 오차 평가 | 완료 | 세 독립 시드에서 두 BF16 출력이 일치했고 여섯 비교쌍이 유효했다. 행당 에너지는 관측값 기준 1.180~1.599% 줄었다. 1,000W 가정의 절감률 하한이 1.5%를 넘긴 시드는 207 하나였다. [보고서와 체크포인트](experiments/rmsnorm-residual/vllm/LONG_WINDOW_ENERGY_512_REPORT.md) · [리뷰 PR](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/57) |
| 512행 BF16 융합 커널의 입력 로드에서 L1 우회 | 완료 | 세 독립 시드에서 `.cg` 처리량 이득은 0.000779~0.007549%로 5% 채택 기준에 못 미쳤다. 두 출력은 비트 단위로 일치했고 H100 자원 표본 133건을 보관했다. 8워프 기준선을 유지한다. [최종 보고서와 원시 기록](experiments/rmsnorm-residual/vllm/input-load-cache-512-results/REPORT.md) · [리뷰 PR](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/59) |
| RMSNorm 4104 인접 너비 재검증 | 완료 | 4104는 두 기준보다 5.33~5.56% 빨라 새 세 시드에서 권고를 재확인했다. 4103·4105도 각각 세 시드에서 기준을 넘었지만 기본 권고를 넓히지 않았고, 4112는 1행 대비 4.83·4.83·5.04%여서 세 시드 기준을 통과하지 못했다. 두 수치 게이트가 12개 checkpoint에서 모두 통과했다. [보고서·원시 기록](results/width-neighborhood/REPORT.md) · [PR #61](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/61) |
| 처리량 크기에서 RMSNorm 행 타일 검증 | 완료 | 32,768행의 폭 네 개와 시드 47–49, 총 12 checkpoint에서 양쪽 수치 게이트·메모리 검사가 통과했다. 2행·4워프 후보는 가장 빠른 1행 기준보다 폭 4103에서 2.986–3.083%, 4105에서 1.866–1.895% 빨랐고, 4104·4112에서는 1.156–1.220% 느렸다. 모두 사전 등록한 5% 채택선을 넘지 못했다. [보고서와 원시 기록](results/throughput-neighborhood/REPORT.md) · [PR #63](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/63) |
| 처리량 크기에서 4행 RMSNorm 타일 조사 | 완료 | 32,768행, 폭 4103·4105에서 4행 후보가 세 시드 모두 5% 기준을 통과했다. 폭 4104·4112에서는 약 1.1% 느려 전체 기본 설정 변경은 거부했다. [전체 12 checkpoint 실측·자원 감사](results/sustained-throughput/PROGRESS.md) · [PR #65](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/65) |
| 32,768행 인접 폭의 제한된 홀수·짝수 타일 선택 조사 | 완료 · 24/24 | 세 시드에서 4행 커널이 가장 빠른 1행과 torch.compile을 모두 5% 이상 앞선 폭은 4,107·4,109·4,111·4,113이다. 등록한 홀수 폭에서 가장 빠른 1행 대비 +11.72% ~ +12.07%, 짝수 폭에서는 -2.11% ~ -1.55%였다. 마지막 측정은 2026-11-29 15:34 KST에 저장했다. [실측·원자료](results/width-dispatch/PROGRESS.md) · [PR #67](https://github.com/hyscodebase/h100-rmsnorm-lab/pull/67) |

## 다음 가설을 고르는 규칙

1. 하나의 입력 크기, 가장 경쟁력 있는 기준 구현, 바꿀 요소 하나를 정한다. 예상 이득, 수치 정확도, 채택 기준을 먼저 기록한다.
2. 커널이나 실행 환경을 바꾸면 새 실험으로 구분한다. 같은 커널 소스와 방법으로 후보와 기준을 함께 측정한다.
3. 정확도와 원시 지연시간을 보관한다. RMSNorm 실험에서 기본 설정을 바꾸려면 동일 후보가 두 시드 모두에서 최선의 기존 1행 설정과 컴파일된 PyTorch보다 각각 5% 이상 빨라야 한다.
4. 이득이 재현되면 인접 입력 크기와 실제 라이브러리 구현에서 검증한다. 이득이 사라지면 경계 입력이나 프로파일러 지표로 원인 후보 하나를 좁힌다. 새 가설은 직전 결과 파일과 연결한다.
5. 한 사이클이 끝나면 이 표에 결정과 근거를 추가하고 다음 계획 JSON을 만든다. 결과가 있는 개인 저장소에서 계속 진행한다. 상류 PR을 제안하려면 현재 상류 구현과의 비교 및 기여 범위를 따로 확인한다.

## 측정 근거 보관

완료한 구간마다 코드 버전과 해시, 재현 인수, 시작·종료 시각, 정확도 검사, 워밍업, 배치별 원시 시간과 GPU 자원 표본을 보관한다. 새로 수집하는 항목은 최초 관측 시점과 단위를 표시한다. 센서 누락과 재시도도 기록한다. 보조 계측값은 같은 장치·실행 시간에 맞춰 별도로 공개하고, 사전에 정한 성능 판정에는 원래 계측 절차를 적용한다. [프리필 실험의 기록 목록](experiments/prefill-gemm/evidence/README.md)

## GitHub에 남기는 실험 기록

실험마다 개인 저장소의 이슈에 질문, 비교할 기준 구현, 채택 조건을 적는다. 연결된 PR에는 측정 전에 정한 계획, 재현 명령, 시드별 원시 측정값, 결과 해석을 모은다. 구현 변경, 실측 결과, 리뷰에 따른 수정은 각각 내용을 설명하는 커밋으로 남긴다.

PR 리뷰에서는 정확도 검사 범위, 같은 실행에서 측정한 기준선, 단위와 통계값, 원시 파일에서 결론을 재현할 수 있는지를 확인한다. 지적 사항에는 수정 커밋과 재검증 결과를 연결한다. 머지 전에는 마지막 코드 변경까지 검토했는지 확인한다. 일시정지 중에는 다음 GPU 작업을 시작하지 않고, 재개할 때 현재 PR의 미해결 리뷰도 확인한다.

PR 리뷰와 H100 측정은 서로 독립적으로 진행할 수 있으므로, 리뷰가 대기 중인 동안 다음 체크포인트 한 개를 실행하고 끝나는 즉시 기록한다. H100에는 동시에 체크포인트 하나만 제출해 기준선과 후보 간 간섭 및 중복 실행을 막는다. 리뷰에서 실행 정확도·계측·결과 해석을 바꾸는 문제가 나오면 현재 체크포인트 경계에서 멈추고, 수정된 소스를 다시 검토한 뒤 이어간다.

## 끊어서 실행하기

폭별 32,768행 실험의 상태는 `python3 experiments/width-dispatch/step.py --status`로 확인한다. `python3 scripts/continue_width_matrix.py --max-steps 24 --publish`는 미완료 조합을 한 번에 한 건씩 실행하고, 완료할 때마다 원자료·영수증·진행표를 PR 브랜치에 기록한다. 실행 중 `python3 experiments/width-dispatch/step.py --pause`를 호출하면 현재 단위 저장 후 멈춘다. `--resume`으로 표시를 해제하고 같은 명령으로 이어간다.

현재 실험의 첫 실행에서 `python3 lab.py init --plan plans/prefill-gemm.json`으로 상태를 만든다. 같은 체크아웃에서 다음 명령을 사용한다.

```bash
python3 lab.py status
python3 lab.py step
python3 lab.py pause
python3 lab.py resume
python3 lab.py run --max-steps 2
```

- **짧게 작업할 때** `step`은 정확도 검사 한 묶음 또는 입력 크기 하나와 시드 하나의 측정만 실행한다. 프리필 계획은 20개 구간으로 나뉘고, 각 구간 안에서 수치 검증도 수행한다. RMSNorm 계획에서는 정확도 검사가 독립 구간이다.
- **이동하기 전** 다른 터미널에서 `pause`를 실행하면 진행 중인 측정이 끝난 뒤 다음 측정을 시작하지 않는다. `status`에서 `pausing`은 마무리 중, `paused`는 연결을 끊어도 되는 상태다. 노트북이 먼저 잠들거나 연결이 끊기면 다음 실행에서 결과를 저장하지 못한 한 구간을 다시 돌린다.
- **돌아왔을 때** `status`로 저장 지점을 확인하고 `resume` 후 `step` 또는 `run --max-steps N`으로 이어간다. 상태 조회와 일시정지는 오프라인에서도 가능하다.
- **Codex에서** “이동할게, 커널 GOAL 일시정지”라고 하면 측정 대기열과 채팅 GOAL을 함께 멈춘다. 작업을 재개할 때는 저장 지점과 소스 버전을 먼저 확인한다.
- **보관 위치** 기본 상태는 이 체크아웃의 `.lab/current`에 남는다. 다른 기기에서 이어갈 때는 같은 소스 버전과 상태 폴더를 함께 옮긴다. 기본 경로를 계속 쓸 때는 완료한 실험의 상태 폴더를 `.lab/history/<실험 ID>`에 보존한 다음 새 계획으로 초기화한다. 별도로 진행 중인 계획은 `--state-dir`로 선택한다.
