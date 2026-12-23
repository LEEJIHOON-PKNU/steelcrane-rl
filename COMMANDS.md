# 학습 명령

공개된 모델은 `02_train_ppo_gpu.py`로 무작위 가중치에서 시작해 학습했습니다. 데이터 준비와 기본 실행 순서는 [README](README.md#시작하기)에 있습니다.

CUDA GPU 1개, Python 3.11, PyTorch, NumPy, pandas가 필요합니다. PyTorch 2.6.0과 2.11.0에서 실행을 확인했습니다.

## 공개된 모델의 학습

```bash
python 02_train_ppo_gpu.py --name seed42 --seed 42 --budget-s 3520 --eval-every-s 240 &
python 02_train_ppo_gpu.py --name seed43 --seed 43 --budget-s 3520 --eval-every-s 240 &
wait
```

- RTX 6000 Ada(48GB) 한 장에서 시드 두 개를 동시에 학습했고 59분 걸렸습니다. 시드마다 환경 65,536개로 약 10억 7천만 스텝을 학습했습니다(초당 약 30만 스텝). GPU 메모리는 시드 하나에 약 6GB를 썼습니다.
- 시드 하나만 학습하려면 README에 있는 명령을 씁니다.
- 평가할 때마다 `outputs/train/<이름>/`에 `<이름>_it<반복 번호>.pt`와 `training_summary.json`을 저장합니다.
- 공개된 모델은 시드 42의 474번째 반복입니다(9억 9,405만 스텝, 시작 54분 뒤). 두 시드의 체크포인트 32개를 10월 검증 데이터 20,480회로 비교해 골랐습니다. 기준은 34초 안에 이송을 끝내고 500kW를 한 번도 넘지 않은 비율입니다. 스크립트가 저장하는 `_best.pt`는 8,192회만으로 고르므로 이 모델과 다를 수 있습니다.
- 학습률이 경과 시간에 맞춰 줄어들기 때문에, 같은 명령을 실행해도 똑같은 모델이 나오지는 않습니다. 느린 GPU에서는 `--budget-s`(초)를 늘려야 같은 양을 학습합니다.

## 메모리가 8GB인 GPU

환경 수를 줄입니다. RTX 5060에서 45초 동안 돌려 실행만 확인했고(초당 20만~30만 스텝), 이 설정으로 끝까지 학습해 보지는 않았습니다.

```bash
python 02_train_ppo_gpu.py --name seed42 --seed 42 --envs 16384 --minibatch 32768 --budget-s 4800 --eval-every-s 240
```

## 학습한 모델 평가

`--ckpt`에는 체크포인트 파일을 지정합니다. 결과는 `outputs/eval_bundle.json`에 저장되고, `06_build_dashboard.py`가 이 파일로 페이지를 만듭니다.

```bash
python -X utf8 03_evaluate_and_roi.py --ckpt outputs/train/seed42/seed42_it0474.pt
```
