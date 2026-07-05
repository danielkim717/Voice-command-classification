# 🎙️ Whisper 기반 한국어 음성 명령어 인식 프로젝트

Whisper 인코더를 활용해 11개의 한국어 음성 명령어를 인식하는 경량 분류 모델을 학습하고,
모바일 환경(PyTorch Lite `.ptl`)에 배포까지 지원하는 프로젝트입니다.

## 📌 프로젝트 개요

OpenAI Whisper의 **인코더(Encoder)** 부분만 잘라내어 전이학습(Transfer Learning)에 활용하고,
그 위에 가벼운 선형 분류기(Classifier)를 얹어 11개의 한국어 명령어를 구분합니다.

| 카테고리 | 명령어 |
| --- | --- |
| 조명 | 불 켜 / 불 꺼 |
| 동작 제어 | 시작해 / 정지해 |
| 이동 | 앞으로 가 / 뒤로 가 |
| 미디어 | 음악 틀어 |
| 통화 | 전화 받아 |
| 시스템 | 모델 학습 / 데이터 준비 / 필터 적용 |

**총 11개 단어**를 학습하며, 정의된 명령어 이외의 입력은 **Unknown(알 수 없음)** 으로 분류하는
신뢰도 기반 거부(rejection) 로직도 포함되어 있습니다.

## 🧠 모델 구조

1. **입력**: 마이크로 들어온 3초 분량의 음성 신호 (16,000Hz 샘플링)
2. **전처리**: STFT(Short Time Fourier Transform)를 통해 Log-Mel Spectrogram으로 변환
3. **인코더**: 사전학습된 Whisper Encoder (Self-Attention 기반)를 통해 고차원 특징 추출
   - Whisper Encoder는 68만 시간 분량의 다국어 음성 데이터로 사전학습됨
   - 사전학습 가중치를 전이학습(fine-tuning)으로 사용
4. **Pooling**: 인코더의 시계열 출력을 Mean Pooling하여 고정 길이 벡터로 압축
5. **분류기**: Linear Layer + Softmax를 통해 11개 명령어에 대한 확률 계산

### Unknown(미등록 명령어) 판별 로직

Softmax 확률(logits)만으로는 클래스 간 점수 차이가 크지 않아 신뢰도 판단이 어려운 문제가 있었습니다.
이를 보완하기 위해, 학습된 모델의 임베딩 공간에서:

- 클래스별 **Prototype(중심 벡터)** 를 계산 (학습 데이터 평균)
- 입력 임베딩과 각 Prototype 간 **Cosine Distance** 측정
- Train 데이터의 거리 분포에서 90 / 95 / 99 퍼센타일을 임계값(threshold) 후보로 사용
- 임계값보다 먼 거리에 위치한 입력은 **Unknown** 으로 분류

## 📁 프로젝트 구조

```
.
├── ML_Project.ipynb      # 전체 파이프라인 (전처리 → 학습 → 평가 → 모바일 익스포트)
├── README.md
├── requirements.txt
└── .gitignore
```

> 현재는 Colab 노트북 하나로 전체 파이프라인이 구성되어 있습니다.
> (데이터 로딩 → 전처리 → 모델 정의 → 학습 → 평가 → Unknown 판별 → 모바일 익스포트 → 데이터 분석 순)

## 🚀 실행 방법 (Google Colab 기준)

1. 노트북을 Google Colab에서 엽니다.
2. 첫 셀에서 필요한 라이브러리를 설치합니다.
   ```bash
   pip install torchaudio librosa pandas scikit-learn tqdm --quiet
   pip install evaluate torchcodec -U transformers datasets accelerate --quiet
   pip install -q git+https://github.com/openai/whisper.git
   ```
3. Google Drive를 마운트하고, 학습/테스트 데이터 경로를 본인 환경에 맞게 수정합니다.
   ```python
   BASE_PATH = "/content/drive/MyDrive/Machine Learning/"
   ```
4. 데이터셋 구조는 `{라벨}_설명.wav` 형식의 파일명을 사용합니다. (예: `1-1_light_on.wav`)
5. 노트북을 순서대로 실행하면 학습 → 평가 → 모바일용 `.ptl` 파일까지 자동으로 생성됩니다.

## 📊 학습 및 평가

- **Optimizer**: Adam (lr=1e-5)
- **Loss**: CrossEntropyLoss
- **Epochs**: 8
- 학습 후 Test Accuracy, Confusion Matrix, Classification Report를 자동 시각화합니다.
- Unknown 클래스를 포함한 Confusion Matrix도 별도로 제공합니다.

## 📱 모바일 배포

학습이 끝난 모델은 PyTorch Mobile용 Lite Interpreter 포맷(`.ptl`)으로 export됩니다.

```python
export_lite_ptl(
    model=model,
    train_loader=train_loader,
    num_labels=NUM_LABELS,
    threshold=THRESHOLD,
    out_name="whisper_kws_mobile.ptl"
)
```

Export된 모델은 `(예측 라벨, 신뢰도, 최소 거리)` 형태의 출력을 반환하며,
앱에서는 이 값을 기반으로 신뢰도 높음/중간/낮음/Unknown을 구분해 사용할 수 있습니다.

## 📈 데이터 분석

MFCC 기반으로 라벨별 평균 템플릿을 만들어 다음을 시각화합니다.

- 라벨 내 평균 유사도
- 라벨 간 유사도 Heatmap
- t-SNE를 통한 2D 임베딩 시각화
- 라벨별 MFCC 평균 패턴 Heatmap

## 🛠️ 사용 기술

- PyTorch / torchaudio
- OpenAI Whisper (Encoder)
- librosa
- scikit-learn (평가 지표, t-SNE)
- matplotlib / seaborn (시각화)

## 📝 참고사항

- 이 노트북은 Google Colab 환경(GPU) 기준으로 작성되었습니다.
- 데이터셋은 개인 음성 녹음 데이터로, 저작권 및 개인정보 이슈로 레포지토리에는 포함하지 않았습니다.
