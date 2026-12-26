# 학습 및 렌더링 명령

공개된 모델은 `02_train_ppo_gpu.py`로 두 단계에 걸쳐 학습했습니다. 데이터 준비와 기본 실행 순서는 [README](README.md#시작하기)에 있습니다.

CUDA GPU 1개, Python 3.11, PyTorch, NumPy, pandas가 필요합니다. PyTorch 2.6.0과 2.11.0에서 실행을 확인했습니다.

## 1단계: 무작위 가중치에서 대규모 학습

```bash
python 02_train_ppo_gpu.py --name seed42 --seed 42 --budget-s 3520 --eval-every-s 240 &
python 02_train_ppo_gpu.py --name seed43 --seed 43 --budget-s 3520 --eval-every-s 240 &
wait
```

- RTX 6000 Ada(48GB) 한 장에서 시드 두 개를 동시에 학습했고 59분 걸렸습니다. 시드마다 환경 65,536개로 약 10억 7,000만 스텝을 학습했습니다(초당 약 30만 스텝).
- 1단계에서 고른 모델은 시드 42의 474번째 반복(`seed42_it0474.pt`, 약 9억 9,405만 스텝)입니다. 두 시드의 체크포인트 32개를 10월 검증 데이터 20,480회로 비교해 34초 안에 500kW를 넘기지 않고 이송을 끝낸 비율이 가장 높은 모델을 골랐습니다.

## 2단계: 500kW 첫 초과 벌점과 고부하 집중 미세조정

1단계 모델(`seed42_it0474.pt`)에서 이어서 학습합니다. 500kW를 처음 넘는 순간 260점 벌점을 주고, 상한 직전(472–500kW)의 약한 경계 벌점을 없앴으며, 공장 전력 400–450kW 구간을 집중 샘플링했습니다.

```bash
python 02_train_ppo_gpu.py \
  --name run2_focus \
  --seed 42 \
  --init outputs/train/seed42/seed42_it0474.pt \
  --envs 32768 --horizon 64 --minibatch 65536 --epochs 3 \
  --warmup 8 --lr-cap 4e-4 --lr-end 2e-5 --ent-coef 0.002 \
  --first-breach-penalty 260 --margin-warn 0 \
  --boost-min-kw 400 --boost-max-kw 450 --std-end 0.09 \
  --budget-s 2600 --eval-every-s 150 --patience 6
```

- RTX 6000 Ada(48GB) 한 장에서 40분 걸렸습니다(313회 반복, 추가 6억 5,641만 스텝, 누적 약 16억 5,046만 스텝).
- 최종 공개 모델은 EMA 가중치인 `run2_focus_it0313_ema.pt`입니다. 10월 검증 데이터 20,480회(10개 시드)와 순위 선정에 쓰지 않은 새 검증 데이터 40,960회(20개 시드) 모두에서 1단계 모델을 전 시드(20/20) 앞섰습니다(전체 96.57% → 97.04%, 고부하 64.47% → 68.90%).
- 학습률이 경과 시간에 맞춰 줄어들기 때문에, 같은 명령을 실행해도 똑같은 모델이 나오지는 않습니다. 느린 GPU에서는 `--budget-s`(초)를 늘려야 같은 양을 학습합니다.

## 시드 재현성 검증 (시드 44~47)

시드마다 위 1단계 명령을 실행하고(`--seed`와 `--name`만 변경), 그 시드의 1단계 `seedNN_best.pt`를 `--init`으로 넘겨 2단계 명령을 `--name focusNN`으로 실행했습니다. RTX 6000 Ada 한 장마다 1단계는 시드 두 개를 동시에, 2단계는 하나씩 학습했습니다.

| 시드 | 1단계 검증 점수 | 2단계 학습량 | 고른 모델 (`focusNN_best.pt`) | 2단계 검증 점수 (전체 / 고부하) |
|---|---:|---:|---|---:|
| 44 | 96.74% | 16.1억 스텝 | 652번째 반복 | 97.25% / 70.39% |
| 45 | 96.64% | 16.2억 스텝 | 773번째 반복 | 97.25% / 70.25% |
| 46 | 96.78% | 16.3억 스텝 | 700번째 반복 | 97.25% / 70.78% |
| 47 | 96.63% | 15.0억 스텝 | 456번째 반복 (EMA) | 97.19% / 69.59% |

- 점수는 학습 중 10월 검증 데이터 8,192회에서 34초 안에 500kW를 넘기지 않고 이송을 끝낸 비율입니다. 표본이 달라 위 공개 모델의 검증 점수(20,480회·40,960회)와 직접 비교할 수 없습니다.
- 11~12월 테스트는 모델을 고르는 데 쓰지 않았고, 고른 모델마다 `03_evaluate_and_roi.py`를 한 번씩 실행했습니다. 결과는 [README](README.md)에 있습니다.

## 출발 대기 규칙 평가

```bash
python -X utf8 07_evaluate_wait_rule.py --ckpt outputs/train/focus4[4-7]/focus4?_best.pt
```

기준값(240~480kW, 대기 없음)별 결과를 `outputs/wait_rule.json`에 저장합니다. 기준값은 10월 검증 데이터로만 고릅니다.

## 4대 운영 시뮬레이션과 충돌 방지 안전장치 평가

```bash
python -X utf8 08_simulate_fleet.py --ckpt outputs/train/focus4[4-7]/focus4?_best.pt --out results/fleet.json
python -X utf8 09_evaluate_interlock.py --ckpt outputs/train/focus4[4-7]/focus4?_best.pt --out results/interlock.json
```

`06_build_dashboard.py`는 `results/fleet.json`을 읽어 페이지 아래쪽의 4대 운영 표를 만듭니다. 공개된 결과(`07`–`09`)는 모두 [`results/`](results)에 있습니다.

## 메모리가 8GB인 GPU

환경 수를 줄여서 실행합니다. RTX 5060에서 짧은 구간 실행을 확인했습니다.

```bash
python 02_train_ppo_gpu.py --name seed42 --seed 42 --envs 16384 --minibatch 32768 --budget-s 4800 --eval-every-s 240
```

## 평가, Isaac Sim 6.3 영상 렌더링, 페이지 생성

`--ckpt`에는 체크포인트 파일을 지정합니다. 평가 결과는 `outputs/eval_bundle.json`에 저장됩니다.

```bash
python -X utf8 03_evaluate_and_roi.py --ckpt outputs/train/run2_focus/run2_focus_it0313_ema.pt
```

NVIDIA Isaac Sim 6.3.0(Python 3.12, `imageio-ffmpeg` 포함) 환경이 있으면 3단계로 실사 영상을 만들고 페이지에 합칠 수 있습니다.

```bash
python 03_isaacsim_render_gpu.py rollout outputs/train/run2_focus/run2_focus_it0313_ema.pt
python3.12 03_isaacsim_render_gpu.py render
python3.12 03_isaacsim_render_gpu.py encode
python -X utf8 06_build_dashboard.py --isaac-dir outputs/isaac_rtx
```
