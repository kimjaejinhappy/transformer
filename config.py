# config.py — 모든 하이퍼파라미터를 한 곳에서 관리해요
#
# 논문: Attention Is All You Need (Vaswani et al., 2017)
# 태스크: 영어 → 독일어 기계번역 (Multi30k 데이터셋)

# ── Transformer 구조 ─────────────────────────────────────────
# 논문 Table 3의 "base model" 기준, Colab에 맞게 축소
D_MODEL   = 256    # 임베딩 차원 (논문: 512)
N_HEADS   = 8      # Multi-Head Attention 헤드 수 (논문: 8)
N_LAYERS  = 3      # Encoder/Decoder 블록 수 (논문: 6)
D_FF      = 512    # FFN 내부 히든 차원 (논문: 2048)
DROPOUT   = 0.1

# ── 학습 설정 ────────────────────────────────────────────────
BATCH_SIZE  = 128
EPOCHS      = 15
LR          = 1e-4  # 사용 안 함(참고용). Noam schedule이 d_model로 LR을 결정해요.
CLIP        = 1.0   # Gradient clipping (exploding gradient 방지)
LABEL_SMOOTHING = 0.1   # 라벨 스무딩 (논문이 사용한 정규화. 정답에 0.9, 나머지에 0.1 분산)
WARMUP_STEPS    = 1000  # Noam schedule warmup 스텝 수(=배치 횟수). 논문은 4000.
                        # Multi30k+batch128 기준 1 epoch≈227 step → 1000이면 약 4~5 epoch 동안 warmup.

# ── 데이터 설정 ──────────────────────────────────────────────
MAX_LEN     = 100  # 최대 시퀀스 길이 (Positional Encoding 범위)
MIN_FREQ    = 2    # 단어 최소 등장 횟수 (이 미만은 <unk> 처리)

# ── 특수 토큰 ────────────────────────────────────────────────
PAD_TOKEN = '<pad>'   # 패딩 (시퀀스 길이 맞추기)
SOS_TOKEN = '<sos>'   # Start of Sentence (디코더 시작 신호)
EOS_TOKEN = '<eos>'   # End of Sentence (디코더 종료 신호)
UNK_TOKEN = '<unk>'   # Unknown token

# ── 경로 ─────────────────────────────────────────────────────
RUNS_DIR   = './runs'
PLOTS_DIR  = './runs/plots'
CHECKPOINT = './runs/best_transformer.pth'
