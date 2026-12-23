# SteelCrane-IsaacRL

철강 공장의 천장크레인이 강철 코일을 옮기는 작업을 시뮬레이션하고, 기존 LQR 제어와 강화학습 제어를 비교한 프로젝트입니다.

2026 GPU 활용 고급캡스톤, 국립부경대학교

결과 페이지: https://leejihoon-pknu.github.io/steelcrane-rl/

## 구성

```
[공장 전력 기록] --> [PyTorch 크레인 시뮬레이터] --> [PPO 학습] --> [LQR과 비교 평가] --> 웹 페이지
```

- 신경망은 이동 속도 한도, 이동을 시작할 시점, 코일을 올리고 내리는 속도를 정합니다. 모터 명령은 LQR 기반의 고정된 수식이 만듭니다.
- 실측값은 공장 전력뿐입니다. 크레인 제원, 공장 배치, 전력 상한 500kW는 가정한 값입니다.
- Isaac Sim은 계산된 움직임을 영상으로 그리는 데만 씁니다. 영상은 준비 중입니다.

## 결과

학교 GPU 서버(RTX 6000 Ada)에서 약 9억 9,400만 스텝을 학습한 모델입니다. 학습에 쓰지 않은 11, 12월 전력 기록으로 2,048회씩 시뮬레이션했습니다.

| 지표 | LQR | 강화학습 |
|---|---:|---:|
| 34초 안에 500kW를 넘기지 않고 이송 완료 | 93.4% | **98.0%** |
| 위와 같은 지표, 고부하 112회 | 8.9% | **67.0%** |
| 평균 이송 시간 | 29.7초 | **21.9초** |
| 이송 중 최대 흔들림 (평균) | 10.7° | **6.8°** |
| 34초 안에 이송 완료 | **100.0%** | 98.9% |
| 위와 같은 지표, 고부하 112회 | **100.0%** | 81.3% |
| 장애물 충돌 | 0회 | 0회 |

고부하는 공장 전력이 이미 320kW 이상인 경우입니다. 강화학습은 전력 상한을 더 잘 지키지만, 고부하에서는 다섯 번에 한 번꼴로 시간 안에 끝내지 못합니다. 따로 시험한 가장 어려운 장면(420kW, 21톤)에서는 32.9초에 도착했지만 전력이 최대 506kW로 상한을 조금 넘었습니다([영상](animations/surge_lqr_vs_ppo_3d.gif)).

## 시작하기

원본 데이터와 학습된 모델은 저장소에 없습니다. [UCI](https://archive.ics.uci.edu/dataset/851/steel+industry+energy+consumption)에서 받은 `Steel_industry_data.csv`를 `data/raw/`에 넣고 차례로 실행합니다. 학습에는 CUDA GPU와 [PyTorch](https://pytorch.org/get-started/locally/)가 필요합니다.

```bash
pip install numpy pandas matplotlib pillow
python -X utf8 01_prepare_factory_data.py
python -X utf8 02_train_ppo_gpu.py --name ppo_eco_safe --seed 42 --budget-s 3520 --eval-every-s 240
python -X utf8 03_evaluate_and_roi.py --ckpt outputs/train/ppo_eco_safe
python -X utf8 06_build_dashboard.py
```

학습은 약 한 시간 걸립니다. 공개된 모델을 고른 방법과 메모리가 8GB인 GPU에서 쓰는 명령은 [COMMANDS.md](COMMANDS.md)에 있습니다.

데이터 출처: 광양 대우스틸의 2018년 전력 기록, V E, Shin, Cho (2021), [Steel Industry Energy Consumption](https://doi.org/10.24432/C52G8C), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). 15분 전력량을 kW로 바꿔 썼습니다.

## 폴더

| 폴더, 파일 | 내용 |
|---|---|
| `01_` ~ `06_` | 데이터 정리, 학습, 평가, 영상과 페이지 생성 |
| `steel_crane_env.py`, `controllers.py` | 크레인 시뮬레이터, LQR 제어기와 신경망 |
| `animations/` | 두 제어기 비교 영상 |
| `isaac_export/` | Isaac Sim용 크레인 모델 (OpenUSD, URDF) |
