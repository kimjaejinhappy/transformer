# Transformer (En→De Translation)

논문 *Attention Is All You Need* (Vaswani et al., 2017)의 Encoder-Decoder Transformer를
밑바닥부터 구현해 Multi30k 영어→독일어 기계번역을 학습합니다.

## 폴더 구조

```
transformer_project/
├── main.py              # 실행 진입점 (학습 / 평가)
├── config.py            # 모든 하이퍼파라미터
├── models/
│   ├── __init__.py
│   └── transformer.py   # Transformer (Embedding · PositionalEncoding · MHA · Encoder/Decoder)
├── train/
│   ├── __init__.py
│   ├── data.py          # Multi30k 다운로드 · Vocabulary · DataLoader
│   ├── supervised.py    # 학습/평가 루프 (train_one_epoch · evaluate · run_training · final_test)
│   └── visualize.py     # 학습 곡선 · 번역 예시 · Cross-Attention Map 시각화
├── data/                # Multi30k 자동 다운로드 (git 추적 제외)
└── runs/                # 체크포인트 · 시각화 결과 (git 추적 제외)
    └── plots/
```

## 실행

```bash
python main.py              # 처음부터 학습
python main.py --eval-only  # 저장된 체크포인트로 번역 결과만 확인
```

> 항상 `transformer_project/` 폴더 안에서 실행하세요. `models`, `train`, `config`를
> import하는 기준 경로가 이 폴더입니다.
