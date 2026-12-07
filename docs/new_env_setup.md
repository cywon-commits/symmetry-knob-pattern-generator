# 새 계산 환경 안내 (Claude Code용)

작성: 2026-12-07. 저장소 `cywon-commits/symmetry-knob-pattern-generator`.
이전 기계(Intel Xeon W-2140B 8코어, 32 GB, GPU 없음, macOS)는 의뢰서 1을 끝냈지만 느렸다. L1 기록에서 뽑은 단계당 시간은 아래 표와 같다. 실행 12개를 동시에 돌린 상태에서 잰 값이다.

| L | 224 | 256 | 320 | 384 |
|---|---|---|---|---|
| unwind, 1000단계당 초 | 10.4 | 14.9 | 25.4 | 36.6 |

이 문서는 의뢰서 2(`docs/handoff_large2.md`)를 새 기계에서 돌리는 데 필요한 것을 모았다.

## 0. 읽을 순서

1. 이 문서
2. `docs/handoff_large2.md`: 무엇을 왜 돌리는지, 판정 기준
3. 필요할 때 `docs/results_large.md`(의뢰서 1 결과)와 `docs/handoff_large.md` 1절(규칙)
4. 이전 기계가 정리를 마쳤다면 `docs/env_prev.md`: 이전 환경 정보, 이미 한 의뢰서 2 실행

## 1. 이전 기계의 정리 여부 확인

`git log --oneline -5`와 `ls out/large/fields/`로 확인한다. 이전 기계 정리 의뢰는 `docs/migration_prev_env.md`에 있다.

- **정리가 끝난 경우:** `out/large/fields/*.npz`(5절의 시작 장)와 `out/large/prev_env.json`이 있다. 이어서 돌릴 의뢰서 2 저장점이 강제 추가되어 있을 수 있다.
- **아직인 경우:** 기다리지 않아도 된다.
  - 1, 2, 3, 4절 작업은 시작 장이 필요 없다.
  - 5절(`frozen`)은 시작 장이 없으면 `run_handoff2.py`가 L1과 같은 명령으로 장을 다시 만든다(`unw_L*_D*_s*_regen`, 8개). 그만큼 시간이 더 든다.
  - 나중에 장이 올라오면, 아직 시작하지 않은 `frozen` 작업은 자동으로 그 장을 쓴다.

## 2. 설치

```
git clone https://github.com/cywon-commits/symmetry-knob-pattern-generator.git
cd symmetry-knob-pattern-generator
python -m pip install -r requirements.txt                 # numpy, scipy, matplotlib
python -m pip install -r requirements-gpu.txt             # NVIDIA GPU가 있을 때만 (CUDA 12)
```
- Python 3.10 이상을 쓴다. 이 저장소는 numpy 2.x, scipy 1.11 이상에서 시험했다.
- CUDA 버전이 다르면 맞는 `cupy-cuda11x` 등을 설치한다.

## 3. 확인 (몇 분)

```
cd code/large
python smoke_test.py            # CPU
python smoke_test.py --gpu      # GPU: 같은 T = 0 실행을 CPU와 비교
python bench.py --L 128 256 512 [--gpu]
```
- `smoke_test.py`는 임시 폴더에만 쓴다. 다음을 확인한다.
  - 두 실행 스크립트가 돌고 이어지는지
  - 의뢰서 2 옵션: `--tag`, `--init`(.npy와 .npz), `--T`, `--eevery`, `--start stripes_mixed`
  - T = 0에서 CPU와 GPU 결과가 일치하는지
- **GPU 일치 확인이 실패하면 GPU로 돌리지 않는다.**
- `bench.py`는 `out/large/bench_<호스트>_<cpu|gpu>.json`을 쓰고, 의뢰서 2 작업별 단일 프로세스 시간을 추정한다.
  - CPU에서는 동시 실행 수만큼 나눈다.
  - L = 224/320(unwind)은 256/512로 잰 값으로 대신 추정한다(위 상한).
  - 이전 기계 기록(`timing_prev_env.json`, 또는 위 표)과 비교해 보고에 적는다.

## 4. 실행 계획

- **CPU:** 물리 코어당 프로세스 하나, `OMP_NUM_THREADS=1`(실행기가 기본으로 설정). L ≤ 256 작업이 많은 `ti`, `split`, `frozen`에 맞다.
- **GPU:** L ≥ 256에서 이득이 크다. GPU 하나에 프로세스 2–4개를 함께 올려 활용률을 채운다. GPU가 여러 개면 `--devices 0,1,...`로 나눈다.
  - `fo`(L = 256, 512)와 `fo1024`(L = 1024)는 GPU에 맞다.
  - 측정은 CPU에서 하므로, `--every`마다 잠깐 CPU를 쓴다.
- **T > 0에서 GPU 난수열은 CPU와 다르다.** 통계적으로는 같지만 값이 비트 단위로 같지는 않다. 어느 실행을 GPU로 돌렸는지 보고에 적는다(phase json의 `args.gpu`에 남는다; unwind는 보고에 적는다).
- 잠자기, 세션 종료, 재부팅에 대비한다.
  - `tmux`나 `nohup`으로 돌린다.
  - 같은 명령을 다시 실행하면 이어진다(phase는 10⁴단계마다, unwind는 chunk마다 저장점).

```
python run_handoff2.py --list                                    # 모든 작업과 상태
nohup python run_handoff2.py --tasks fo,frozen,ti,fo1,seeds,split --nproc <N> [--gpu --devices 0] \
      > ../../out/large/logs/h2_queue.log 2>&1 &
```

**작업 이름과 의뢰서 2의 절**

| 작업 | 절 | 우선순위 | 실행 수 | 내용 |
|---|---|---|---|---|
| `fo` | 1 | 1 | 28 | κ = 0 일차 전이: L 256/512 × T 7점 × stripes/quench, seed 0 |
| `frozen` | 5 | 2 | 64 (+재생성 8) | 잡음 실행 다음 T = 0 식힘(의존성은 실행기가 처리), 대조군 D = 0.002 |
| `ti` | 3 | 3 | 144 | T_I 평형: κ 0.1/0.2 × T 6점 × L 3개 × seed 2개 × 시작 2개 |
| `fo1` | 1 | 1의 보충 | 28 | seed 1. 경계 근처만 돌리려면 `--T_only 0.476,0.477,0.478` |
| `seeds` | 2 | 4 | 60 | κ 0.1/0.2/0.3의 전이점 seed 1, 2 |
| `split` | 4 | 5 | 48 | D 0.0011–0.0014 × L 4개 × seed 3개 |
| `fo1024` | 1 | 선택 | 14 | L = 1024. GPU가 있을 때만 |

- 자원이 넉넉하면 모두 한꺼번에 넣어도 된다. 실행기는 우선순위대로 꺼내 돌린다.
- **이름 규칙:** 모든 의뢰서 2 실행에는 꼬리표 `_h2`가 붙는다(5절은 `_h2_T<T>`와 `_h2_T<T>_q`). 앞선 L1/L2/L3 결과와 같은 매개변수여도 파일 이름이 겹치지 않는다.
  - 의뢰서 2 본문의 명령을 손으로 돌릴 때도 `--tag`를 반드시 붙인다.
  - 꼬리표 없이 돌리면, 기존 파일이 있는 매개변수는 "이미 끝남"으로 건너뛰거나 기존 기록을 이어 쓴다.

## 5. 분석

| 절 | 명령 | 출력 |
|---|---|---|
| 1 | `python analyze_firstorder.py` | `out/large/L1fo_v2_summary.json`, `out/large/fo_PE.png`: (L, T)별 P(E), V_L, 봉우리 수와 골 깊이, 잠열, 이력 크기, 실행별 앞뒤 절반 평균과 전환 횟수 |
| 2, 3 | `python analyze_L23.py --tag _h2 --summary L23_v2_summary.json` | 실행별 측정 평균과 Binder 값 |
| 4 | `python analyze_L1.py --tag _h2 --summary L1_v2_split_summary.json` | 온전/갈라짐/소멸 분류 |
| 5 | `python analyze_L1.py --tag "_h2_T.*_q" --summary L1_v2_frozen_summary.json` | 식힌 장의 E_ring과 결함 수 |

- **요약 파일 이름 주의:** `--summary` 없이 분석을 돌리면 기존 `L1_summary.json`과 `L23_summary.json`이 덮어써진다. 반드시 새 이름을 준다.
- 3절의 L 사이 Binder 교차와 2절의 seed 간 표준편차는 `L23_v2_summary.json`에서 계산한다. 필요한 짧은 분석 스크립트는 `code/large/`에 새 이름으로 추가한다.
- 1절은 `fo1` 결과가 들어오면 다시 돌린다. 같은 (L, T)의 seed를 모아 계산한다.

## 6. 보고와 규칙

- 결과는 `docs/results_large2.md`에 의뢰서 2의 1–5절 "판정" 표로 적는다. 머리말에 다음을 적는다.
  - 새 기계 사양
  - `bench.py` 결과
  - CPU/GPU 사용 구분
- 요약 JSON(`out/large/L*_v2*_summary.json`)과 그림을 함께 커밋·푸시한다.
- 커밋 작성자는 `Changyeon Won <cywon@khu.ac.kr>`이다. 커밋 메시지 끝에 다음 두 줄을 붙인다.
  ```
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_01FZuPgHj2XXkfYQ9wq89GLT
  ```
- `out/large/` 아래에만 쓰고, `out/`의 기존 파일은 덮어쓰지 않는다.
- 큰 `.npy`와 저장점은 커밋하지 않는다. 예외는 `out/large/fields/`다.
- 진행 중 중간 보고를 하려면, 우선순위 1–2(`fo`, `frozen`)가 끝난 시점에 `docs/results_large2.md`를 먼저 올려도 된다.

## 7. 이번에 바뀐 코드 (2026-12-07, 의뢰서 2 작성 뒤)

| 파일 | 바뀐 점 |
|---|---|
| `large_phase.py` | `--tag` 추가. 의뢰서 2의 원래 명령에서 3절(κ = 0.1의 0.35–0.36, κ = 0.2의 0.084 등)과 1절 일부가 앞선 실행과 이름이 겹쳤다. 그대로 두면 "이미 끝남"으로 건너뛰었을 문제다. |
| `large_unwind.py` | `--init`이 `.npz`(키 `m`)도 받는다. 시작 장 모양을 검사하고 다시 정규화한다. |
| `analyze_L1.py`, `analyze_L23.py` | `--tag`(정규식)로 실행을 고르고 `--summary`로 출력 이름을 정한다. 기존 요약을 덮어쓰지 않는다. `analyze_L1.py`는 `.npy`가 없으면 `out/large/fields/*.npz`를 쓴다. |
| 새 파일 | `run_handoff2.py`(작업 대기열), `analyze_firstorder.py`(1절), `smoke_test.py`, `bench.py`, `export_prev_env.py`(이전 기계용) |
