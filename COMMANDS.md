# 학습 및 렌더링 명령

공개된 모델은 `02_train_ppo_gpu.py`로 두 단계에 걸쳐 학습했습니다. 데이터 준비와 기본 실행 순서는 [README](README.md#5-아카이브-구성-및-실행-참고)에 있습니다.

CUDA GPU 1개, Python 3.11, PyTorch, NumPy, pandas가 필요합니다. PyTorch 2.6.0과 2.11.0에서 실행을 확인했습니다.

## 1단계: 무작위 가중치에서 대규모 학습

```bash
python 02_train_ppo_gpu.py --name seed46 --seed 46 --budget-s 3520 --eval-every-s 240 &
python 02_train_ppo_gpu.py --name seed47 --seed 47 --budget-s 3520 --eval-every-s 240 &
wait
```

- RTX 6000 Ada(48GB) 한 장에서 시드 두 개를 동시에 학습했고 59분 걸렸습니다. 시드마다 환경 65,536개로 약 10억 7,000만 스텝을 학습했습니다(초당 약 30만 스텝).
- 공개 모델(시드 46)은 1단계 474번째 반복(EMA, 약 9억 9,405만 스텝, `seed46_best.pt`)에서 2단계를 시작했습니다. 10월 검증 데이터 8,192회에서 34초 안에 500kW를 넘기지 않고 이송을 끝낸 비율이 가장 높은 시점입니다.

## 2단계: 500kW 첫 초과 벌점과 고부하 집중 미세조정

1단계 모델(`seed46_best.pt`)에서 이어서 학습합니다. 500kW를 처음 넘는 순간 260점 벌점을 주고, 상한 직전(472–500kW)의 약한 경계 벌점을 없앴으며, 공장 전력 400–450kW 구간을 집중 샘플링했습니다.

```bash
python 02_train_ppo_gpu.py \
  --name focus46 \
  --seed 46 \
  --init outputs/train/seed46/seed46_best.pt \
  --envs 32768 --horizon 64 --minibatch 65536 --epochs 3 \
  --warmup 8 --lr-cap 4e-4 --lr-end 2e-5 --ent-coef 0.002 \
  --first-breach-penalty 260 --margin-warn 0 \
  --boost-min-kw 400 --boost-max-kw 450 --std-end 0.09 \
  --budget-s 2600 --eval-every-s 150 --patience 6
```

- RTX 6000 Ada(48GB) 한 장에서 43분 걸렸습니다(777회 반복, 16억 2,949만 스텝).
- 최종 공개 모델은 700번째 반복의 `focus46_best.pt`입니다(추가 14억 6,801만 스텝, 누적 약 24억 6,206만 스텝). 10월 검증 점수는 1단계보다 전체 96.78% → 97.25%, 고부하 65.87% → 70.78%로 올랐습니다.
- 이 저장소의 [`models/`](models)에 네 시드의 최종 모델이 있습니다. 공개하면서 학습 서버의 폴더 경로만 지웠고 가중치는 그대로라, 파일 해시는 `isaac_video/render_meta.json`에 적힌 값과 다릅니다.
- 학습률이 경과 시간에 맞춰 줄어들기 때문에, 같은 명령을 실행해도 똑같은 모델이 나오지는 않습니다. 느린 GPU에서는 `--budget-s`(초)를 늘려야 같은 양을 학습합니다.

## 시드 재현성 검증 (시드 44~47)

시드마다 위 1단계 명령을 실행하고(`--seed`와 `--name`만 변경), 그 시드의 1단계 `seedNN_best.pt`를 `--init`으로 넘겨 2단계 명령을 `--name focusNN`으로 실행했습니다. RTX 6000 Ada 한 장마다 1단계는 시드 두 개를 동시에, 2단계는 하나씩 학습했습니다.

| 시드 | 1단계 검증 점수 | 2단계 학습량 | 고른 모델 (`focusNN_best.pt`) | 2단계 검증 점수 (전체 / 고부하) |
|---|---:|---:|---|---:|
| 44 | 96.74% | 16.1억 스텝 | 652번째 반복 | 97.25% / 70.39% |
| 45 | 96.64% | 16.2억 스텝 | 773번째 반복 | 97.25% / 70.25% |
| 46 | 96.78% | 16.3억 스텝 | 700번째 반복 | 97.25% / 70.78% |
| 47 | 96.63% | 15.0억 스텝 | 456번째 반복 (EMA) | 97.19% / 69.59% |

- 점수는 학습 중 10월 검증 데이터 8,192회에서 34초 안에 500kW를 넘기지 않고 이송을 끝낸 비율입니다. 공개 모델은 이 점수가 가장 높은 시드 46입니다(전체는 세 시드가 동점이라 고부하 점수로 정했습니다).
- 11~12월 테스트는 모델을 고르는 데 쓰지 않았고, 고른 모델마다 `03_evaluate_and_roi.py`를 한 번씩 실행했습니다. 결과는 [README](README.md)에 있습니다.

## 출발 대기 규칙 평가

```bash
python -X utf8 07_evaluate_wait_rule.py --ckpt models/focus4[4-7]_best.pt
```

기준값(240~480kW, 대기 없음)별 결과를 `outputs/wait_rule.json`에 저장합니다. 기준값은 10월 검증 데이터로만 고릅니다.

## 4대 운영 시뮬레이션과 충돌 방지 안전장치 평가

```bash
python -X utf8 08_simulate_fleet.py --ckpt models/focus4[4-7]_best.pt --out results/fleet.json
python -X utf8 09_evaluate_interlock.py --ckpt models/focus4[4-7]_best.pt --out results/interlock.json
```

`06_build_dashboard.py`는 `results/fleet.json`을 읽어 페이지 아래쪽의 4대 운영 표를 만듭니다. 공개된 결과(`07`–`09`)는 모두 [`results/`](results)에 있습니다.

## 메모리가 8GB인 GPU

환경 수를 줄여서 실행합니다. RTX 5060에서 짧은 구간 실행을 확인했습니다.

```bash
python 02_train_ppo_gpu.py --name seed46 --seed 46 --envs 16384 --minibatch 32768 --budget-s 4800 --eval-every-s 240
```

## 평가, Isaac Sim 6.3 영상 렌더링, 페이지 생성

`--ckpt`에는 체크포인트 파일을 지정합니다. 평가 결과는 `outputs/eval_bundle.json`에 저장됩니다.

```bash
python -X utf8 03_evaluate_and_roi.py --ckpt models/focus46_best.pt
```

NVIDIA Isaac Sim 6.3.0(Python 3.12, `imageio-ffmpeg` 포함) 환경이 있으면 3단계로 실사 영상을 만들고 페이지에 합칠 수 있습니다.

```bash
python 03_isaacsim_render_gpu.py rollout models/focus46_best.pt
python3.12 03_isaacsim_render_gpu.py render
python3.12 03_isaacsim_render_gpu.py encode
python -X utf8 06_build_dashboard.py --isaac-dir outputs/isaac_rtx
```

- 화면이 없는 서버에서는 `libGL.so.1`, `libGLU.so.1`, `libXt.so.6`, `libvulkan.so.1`이 필요합니다. 없으면 Isaac Sim이 셰이더 컴파일 단계에서 멈춥니다.
- Vulkan은 `CUDA_VISIBLE_DEVICES`를 무시하므로, GPU가 여러 장이면 `ISAAC_ACTIVE_GPU=<번호>`로 카드를 지정합니다.
- 렌더링 없이 지금 페이지만 다시 만들려면 `--eval-bundle results/eval_bundle_seed46.json --isaac-dir isaac_video`를 씁니다.
