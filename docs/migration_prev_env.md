# 이전 환경 정리 의뢰서 (Claude Code용, 이전 기계에서 한 번만)

작성: 2026-12-07. 저장소 `cywon-commits/symmetry-knob-pattern-generator`.
큰 계산을 다른 기계로 옮긴다. 이 문서는 **의뢰서 1(`docs/handoff_large.md`)을 돌린 이전 기계**에서 실행한다. 목적은 이전 기계에만 있는 정보를 GitHub에 올려 새 기계가 이어받게 하는 것이다. 새 기계에서 할 일은 `docs/new_env_setup.md`에 있다.

## 옮겨야 하는 것

| 무엇 | 왜 필요한가 | 어떻게 |
|---|---|---|
| D = 0과 D = 0.002의 L1 최종 장 (L = 224, 320, seed 0, 1: 8개) | 의뢰서 2의 5절이 이 장에서 시작한다. 없으면 새 기계가 2×10⁶단계짜리 실행 8개로 다시 만들어야 한다. | `export_prev_env.py`가 float32 압축 `.npz`로 `out/large/fields/`에 만든다. 약 7 MB. |
| 기계와 소프트웨어 정보, 단계당 실제 시간 | 새 기계 비용 추정과 결과 비교(CPU/GPU, BLAS 차이)에 쓴다. | `out/large/prev_env.json`, `out/large/timing_prev_env.json` |
| 이미 시작한 의뢰서 2 실행 | 이어서 돌리거나 다시 돌리지 않게 하기 위해서다. 의뢰서 2의 원래 명령에는 꼬리표가 없어서, 앞선 결과와 이름이 겹쳤다. | `--adopt`가 새 이름 규칙(`_h2`)으로 바꾸고, 진행 중인 저장점을 강제로 올린다. |
| 커밋하지 않은 코드·문서 수정 | 새 기계의 코드가 이전 기계와 같아야 한다. | 일반 커밋 |
| 이전 환경에서 무엇이 부족했는지 | 새 환경 설정과 일정에 반영한다. | `docs/env_prev.md` |

## 순서

0. **돌고 있는 작업 멈추기.** 의뢰서 2의 실행이 돌고 있으면 프로세스를 끝낸다. `large_unwind.py`는 매 chunk마다, `large_phase.py`는 10⁴단계마다 저장점을 남기므로 새 기계에서 이어진다. 잠자기 방지(`caffeinate`)도 끝낸다.

1. **로컬 변경 보존 후 최신으로.**
   ```
   git status
   git stash list
   ```
   커밋하지 않은 코드·문서 수정이 있으면 먼저 커밋한다(덮어쓰지 않게). 그다음 아래를 실행한다. 충돌이 나면 덮어쓰지 말고 보고한다.
   ```
   git pull --rebase origin main
   ```

2. **확인 실행.**
   ```
   cd code/large
   python export_prev_env.py --dry-run
   ```
   출력에서 세 가지를 확인한다.
   - `fields_missing`이 비어 있는지. 비어 있지 않으면 그 장의 `.npy`가 지워진 것이다. 그대로 보고한다.
   - `handoff2_runs_found`에 의뢰서 2 실행이 몇 개 있는지.
   - `local_only_out_files`의 크기.

3. **내보내기.**
   ```
   python export_prev_env.py --adopt
   ```
   - 남은 L1 장 전부(약 60 MB)도 보내고 싶으면 `--all-fields`를 붙인다. 필수는 아니다.
   - `--adopt`는 의뢰서 2로 판정된 실행 파일(`.json`, `.npy`, `_ckpt.npz`, `.done`, 로그)의 이름을 `_h2` 규칙으로 바꾼다. 이름이 이미 있으면 바꾸지 않는다.
   - 판정 규칙은 다음과 같다.
     - `--eevery` 또는 `stripes_mixed`를 썼다.
     - κ = 0이고 eq/meas = 4×10⁵/8×10⁵이다.
     - eq/meas = 8×10⁵/4×10⁵이다.
     - κ ∈ {0.1, 0.2, 0.3}, L ∈ {256, 512}, seed 1–2, stripes 시작이다.
     - D ∈ {0.0011–0.0014}이다.
     - 꼬리표가 `_T<T>` 또는 `_T<T>_q`이다.
   - 규칙에 맞지 않는 의뢰서 2 실행이 있으면 손으로 이름을 바꾸고 `docs/env_prev.md`에 적는다.

4. **진행 중인 의뢰서 2 저장점 올리기.** 이 파일들은 `.gitignore` 대상이므로 강제로 추가한다.
   - 끝난 실행: `.json`만 올린다(이미 추적 대상).
   - 끝나지 않은 실행:
     - phase: `ph_*_h2_ckpt.npz`와 `ph_*_h2.json`
     - unwind: `unw_*_h2*.npy`와 `.json`
   - 합계 100 MB, 파일당 50 MB를 넘지 않게 진행이 많이 된 것부터 고른다.
   ```
   git add -f out/large/ph_..._h2_ckpt.npz out/large/unw_..._h2.npy
   ```
   - 고르지 못한 것은 새 기계에서 처음부터 다시 돈다. 그 목록을 `docs/env_prev.md`에 적는다.

5. **`docs/env_prev.md` 쓰기.** `prev_env.json`을 사람이 읽을 수 있게 요약하고, 다음을 덧붙인다.
   - 기계: CPU, 물리/논리 코어, 메모리, OS, Python·numpy·scipy 버전, BLAS(Accelerate/OpenBLAS/MKL)
   - 동시 실행 수(NPROC)와 단계당 시간(`timing_prev_env.json` 요약 표)
   - 의뢰서 1 각 단계(L1, L2+L3 단계 A–D)에 실제로 걸린 벽시계 시간
   - **무엇이 부족했는가:** 속도, 잠자기·재부팅, 메모리, 디스크, 발열, 세션 시간 제한, 동시 실행 수 제한 등. 겪은 순서대로 쓴다.
   - 의뢰서 2에서 이미 한 것과 남은 것(3–4단계 결과)
   - 문서에 없던 수정이나 주의 사항(분석 기준, 손으로 바꾼 것 등)

6. **커밋·푸시.**
   - 올릴 것:
     - `docs/env_prev.md`
     - `out/large/prev_env.json`, `out/large/timing_prev_env.json`
     - `out/large/fields/`
     - 이름이 바뀐 의뢰서 2 파일과 4단계의 저장점
     - 로컬 코드 수정
   - 커밋 작성자와 서명 두 줄은 `docs/handoff_large.md` 1절과 같다.
   - 위에 적은 것 외의 큰 `.npy`는 올리지 않는다.
   - `out/`의 기존 파일은 덮어쓰지 않는다.

7. **채팅 보고.** 다음 다섯 가지를 몇 줄로 보고한다.
   - 커밋 해시
   - 올린 장의 수와 크기
   - 빠진 장
   - 의뢰서 2 실행의 완료·진행·미착수 수
   - 이전 환경이 부족했던 주된 이유
