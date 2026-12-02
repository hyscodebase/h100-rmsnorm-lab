# 저장·중단·재개

현재 계획은 새8401..8406×풀1/64/1152의18단위144구간이다. 같은 크기 안에서는 모든 조건이 고정된R8묶음을 사용하며512행384/2048행78를 실행 중 바꾸지 않는다. 원래13개 소스와 native checkout을 본측정 동안 고정한다.

`python3 -B analysis/packing-current-c-rows/monitor.py`는 durable JSON만 읽으며 추가 GPU/NVML 조회를 만들지 않는다. `python3 -B analysis/packing-current-c-rows/session.py --status`로 로컬 영수증을 확인한다.

`--pause`는 현재 단위 저장 뒤 다음 제출을 막는다. 사용자가 즉시 중단을 요청하면`--stop`으로 PAUSED를 먼저 저장하고 현재 출력 경로에 정확히 대응하는 소유 public supervisor만 종료한다. 종료 영수증·프로세스 부재·닫힌 기록·코디네이터 종료를 모두 확인한다. 부분 자료는 별도 보존하고18완결 단위에 합산하지 않는다. 광범위 kill이나 실패 출력명 재사용은 하지 않는다.

모든 기존 단위가 accepted인 경계 일시정지는`--resume`으로 해제하고`python3 -B experiments/packing-current-c-rows/campaign.py --run --config experiments/packing-current-c-rows/reviewed-timing-config.json`으로 미완료 조건만 이어간다. 중간 종료/불확실 영수증이 있으면 자동 재개가 거부되므로, 원본 보존·별도 실행 정체성·명시적 검토를 먼저 수행한다.

`python3 -B analysis/packing-current-c-rows/publish.py --stage timing`은 닫힌 자료만 복사하고 파일 기반 재구성과 검증을 수행한다. 보고/검토는 GPU 수집과 병행할 수 있지만 다른 GPU 실험을 중복 제출하지 않는다.

A는 검증된 현재 C++이고 B는 기존4물리 워프 구현이다. C++ 기준과의 직접 비교이며 이전4/2비교 이득을 가져와 채택하지 않는다.
