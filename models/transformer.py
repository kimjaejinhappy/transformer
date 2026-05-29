# model.py — Transformer 전체 구조 (논문 그대로)
#
# 논문: Attention Is All You Need (Vaswani et al., 2017)
#
# 구조 흐름:
#
#  [Encoder]                          [Decoder]
#  src 토큰                           trg 토큰 (한 칸씩 밀린 것)
#    ↓ InputEmbedding                   ↓ InputEmbedding
#    ↓ PositionalEncoding               ↓ PositionalEncoding
#    ↓ EncoderLayer × N                 ↓ DecoderLayer × N
#      ├ MultiHeadSelfAttention           ├ Masked MultiHeadSelfAttention  ← 미래 토큰 가리기
#      ├ Add & Norm                       ├ Add & Norm
#      ├ FeedForward                      ├ Cross-Attention (src 참조)
#      └ Add & Norm                       ├ Add & Norm
#                                         ├ FeedForward
#                                         └ Add & Norm
#                                       ↓ Linear + Softmax
#                                     다음 토큰 예측
#
# ViT와의 연결:
#   ViT의 MultiHeadSelfAttention = 이 파일의 MultiHeadAttention (Self-Attention 모드)
#   ViT의 TransformerEncoderBlock = 이 파일의 EncoderLayer
#   ViT에는 Decoder가 없었음 (분류 태스크라 필요 없었음)

import math
import torch
import torch.nn as nn
import config


# ────────────────────────────────────────────────────────────
# 1. Input Embedding
# ────────────────────────────────────────────────────────────

class InputEmbedding(nn.Module):
    """
    토큰 인덱스 → 임베딩 벡터

    논문: 'We use learned embeddings to convert the input tokens
           and output tokens to vectors of dimension d_model'
    논문 트릭: 임베딩 가중치에 sqrt(d_model)을 곱함
               → Positional Encoding과 스케일을 맞추기 위함
    """
    def __init__(self, vocab_size: int, d_model: int = config.D_MODEL):
        super().__init__()
        self.d_model = d_model
        self.embed   = nn.Embedding(vocab_size, d_model, padding_idx=0)

    def forward(self, x):
        # x: (B, seq_len)  →  (B, seq_len, d_model)
        return self.embed(x) * math.sqrt(self.d_model)


# ────────────────────────────────────────────────────────────
# 2. Positional Encoding
# ────────────────────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    """
    위치 정보를 sin/cos 함수로 인코딩

    논문 수식:
        PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    - 학습 파라미터가 아님 (고정값)
    - RNN과 달리 Transformer는 순서를 모르기 때문에
      위치 정보를 임베딩에 직접 더해줘야 함

    ViT와의 차이:
        ViT는 학습 가능한 Positional Embedding을 사용했고
        Transformer 논문은 고정된 sin/cos을 사용함
    """
    def __init__(self, d_model: int = config.D_MODEL, max_len: int = config.MAX_LEN):
        super().__init__()
        self.dropout = nn.Dropout(config.DROPOUT)

        # (max_len, d_model) 크기의 PE 테이블을 미리 계산
        pe  = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()          # (max_len, 1)
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )  # (d_model/2,)

        pe[:, 0::2] = torch.sin(pos * div)   # 짝수 차원: sin
        pe[:, 1::2] = torch.cos(pos * div)   # 홀수 차원: cos

        pe = pe.unsqueeze(0)                 # (1, max_len, d_model)
        self.register_buffer('pe', pe)       # 학습 파라미터 X, 저장은 O

    def forward(self, x):
        # x: (B, seq_len, d_model)
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# ────────────────────────────────────────────────────────────
# 3. Multi-Head Attention
# ────────────────────────────────────────────────────────────

class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention — Self-Attention과 Cross-Attention 모두 처리

    논문 수식:
        Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) * V
        MultiHead(Q,K,V) = Concat(head_1, ..., head_h) * W^O

    사용 방식:
        Self-Attention:  query=key=value=x (같은 입력)
        Cross-Attention: query=디코더 출력, key=value=인코더 출력

    ViT와의 차이:
        ViT는 Self-Attention만 사용
        Transformer Decoder는 Self-Attention + Cross-Attention 둘 다 사용
    """
    def __init__(self, d_model: int = config.D_MODEL, n_heads: int = config.N_HEADS):
        super().__init__()
        assert d_model % n_heads == 0

        self.d_model  = d_model
        self.n_heads  = n_heads
        self.d_k      = d_model // n_heads   # 헤드 하나의 차원
        self.scale    = self.d_k ** -0.5

        # Q, K, V, Output 각각 별도 Linear (논문 구조)
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(config.DROPOUT)

    def forward(self, query, key, value, mask=None):
        """
        Args:
            query: (B, q_len, d_model)
            key:   (B, k_len, d_model)
            value: (B, v_len, d_model)
            mask:  패딩 또는 미래 토큰 마스킹
        """
        B = query.size(0)
        H = self.n_heads

        # Linear 변환 후 헤드 차원으로 분리
        # (B, seq_len, d_model) → (B, n_heads, seq_len, d_k)
        def split_heads(x):
            return x.reshape(B, -1, H, self.d_k).transpose(1, 2)

        Q = split_heads(self.W_q(query))   # (B, H, q_len, d_k)
        K = split_heads(self.W_k(key))     # (B, H, k_len, d_k)
        V = split_heads(self.W_v(value))   # (B, H, v_len, d_k)

        # Scaled Dot-Product Attention
        scores = (Q @ K.transpose(-2, -1)) * self.scale   # (B, H, q_len, k_len)

        # 마스크 적용: 마스킹할 위치를 -inf로 채워 softmax 후 0이 되게 함
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attn = scores.softmax(dim=-1)
        attn = self.dropout(attn)

        # 가중합 + 헤드 합치기
        out = (attn @ V)                                   # (B, H, q_len, d_k)
        out = out.transpose(1, 2).reshape(B, -1, self.d_model)  # (B, q_len, d_model)
        return self.W_o(out)


# ────────────────────────────────────────────────────────────
# 4. Position-wise Feed-Forward Network
# ────────────────────────────────────────────────────────────

class FeedForward(nn.Module):
    """
    논문 수식: FFN(x) = max(0, xW1 + b1)W2 + b2
    (논문은 ReLU, 실제로는 ReLU나 GELU 둘 다 잘 작동해요)

    ViT의 MLPBlock과 구조가 동일해요.
    """
    def __init__(self, d_model: int = config.D_MODEL, d_ff: int = config.D_FF):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(d_ff, d_model),
            nn.Dropout(config.DROPOUT),
        )

    def forward(self, x):
        return self.net(x)


# ────────────────────────────────────────────────────────────
# 5. Encoder Layer (= ViT의 TransformerEncoderBlock)
# ────────────────────────────────────────────────────────────

class EncoderLayer(nn.Module):
    """
    논문 수식:
        x = LayerNorm(x + SelfAttention(x))
        x = LayerNorm(x + FFN(x))

    ViT와의 차이:
        ViT는 Pre-LN (LN → Attention → + Residual)
        이 논문은 Post-LN (Attention → + Residual → LN)
        둘 다 맞는 구현이고, 현재는 Pre-LN이 더 학습 안정적으로 알려져 있어요
    """
    def __init__(self):
        super().__init__()
        self.self_attn = MultiHeadAttention()
        self.ff        = FeedForward()
        self.norm1     = nn.LayerNorm(config.D_MODEL)
        self.norm2     = nn.LayerNorm(config.D_MODEL)
        self.dropout   = nn.Dropout(config.DROPOUT)

    def forward(self, x, src_mask):
        # Self-Attention + Residual + LayerNorm
        x = self.norm1(x + self.dropout(self.self_attn(x, x, x, src_mask)))
        # FFN + Residual + LayerNorm
        x = self.norm2(x + self.dropout(self.ff(x)))
        return x


# ────────────────────────────────────────────────────────────
# 6. Decoder Layer
# ────────────────────────────────────────────────────────────

class DecoderLayer(nn.Module):
    """
    Encoder와 다른 점: Attention이 2개

    1. Masked Self-Attention:
       - 디코더가 미래 토큰을 못 보게 마스킹
       - "cat"을 예측할 때 "the cat" 중 "cat" 이후를 가림
       - 이게 없으면 학습 시 정답을 미리 보는 치팅이 됨

    2. Cross-Attention (Encoder-Decoder Attention):
       - Query: 디코더의 현재 상태
       - Key, Value: 인코더의 출력 (입력 문장 전체)
       - "지금 내가 생성하려는 단어와 가장 관련 있는
          입력 단어가 어디야?" 를 계산
    """
    def __init__(self):
        super().__init__()
        self.masked_self_attn = MultiHeadAttention()   # Masked Self-Attention
        self.cross_attn       = MultiHeadAttention()   # Cross-Attention
        self.ff               = FeedForward()
        self.norm1 = nn.LayerNorm(config.D_MODEL)
        self.norm2 = nn.LayerNorm(config.D_MODEL)
        self.norm3 = nn.LayerNorm(config.D_MODEL)
        self.dropout = nn.Dropout(config.DROPOUT)

    def forward(self, x, enc_out, src_mask, trg_mask):
        # 1. Masked Self-Attention (미래 토큰 마스킹)
        x = self.norm1(x + self.dropout(self.masked_self_attn(x, x, x, trg_mask)))

        # 2. Cross-Attention (인코더 출력 참조)
        #    Query=디코더, Key=Value=인코더 출력
        x = self.norm2(x + self.dropout(self.cross_attn(x, enc_out, enc_out, src_mask)))

        # 3. FFN
        x = self.norm3(x + self.dropout(self.ff(x)))
        return x


# ────────────────────────────────────────────────────────────
# 7. Encoder (EncoderLayer × N)
# ────────────────────────────────────────────────────────────

class Encoder(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.embed = InputEmbedding(vocab_size)
        self.pe    = PositionalEncoding()
        self.layers = nn.ModuleList([EncoderLayer() for _ in range(config.N_LAYERS)])
        self.norm   = nn.LayerNorm(config.D_MODEL)

    def forward(self, src, src_mask):
        x = self.pe(self.embed(src))
        for layer in self.layers:
            x = layer(x, src_mask)
        return self.norm(x)   # (B, src_len, d_model)


# ────────────────────────────────────────────────────────────
# 8. Decoder (DecoderLayer × N)
# ────────────────────────────────────────────────────────────

class Decoder(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.embed  = InputEmbedding(vocab_size)
        self.pe     = PositionalEncoding()
        self.layers = nn.ModuleList([DecoderLayer() for _ in range(config.N_LAYERS)])
        self.norm   = nn.LayerNorm(config.D_MODEL)

    def forward(self, trg, enc_out, src_mask, trg_mask):
        x = self.pe(self.embed(trg))
        for layer in self.layers:
            x = layer(x, enc_out, src_mask, trg_mask)
        return self.norm(x)   # (B, trg_len, d_model)


# ────────────────────────────────────────────────────────────
# 9. Transformer 전체 모델
# ────────────────────────────────────────────────────────────

class Transformer(nn.Module):
    """
    Encoder-Decoder Transformer (논문 Figure 1 그대로)

    입력 흐름:
        src (영어 토큰)  → Encoder → enc_out
        trg (독일어 토큰, 한 칸 shift) → Decoder(enc_out 참조) → 다음 토큰 예측
    """
    def __init__(self, src_vocab_size: int, trg_vocab_size: int):
        super().__init__()
        self.encoder = Encoder(src_vocab_size)
        self.decoder = Decoder(trg_vocab_size)
        # 최종 Linear: d_model → trg_vocab_size (각 위치의 다음 토큰 확률)
        self.out_proj = nn.Linear(config.D_MODEL, trg_vocab_size)

        # 논문 트릭: 가중치 초기화 (Xavier uniform)
        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def make_src_mask(self, src, pad_idx: int):
        """
        패딩 마스크: <pad> 토큰 위치를 0으로
        shape: (B, 1, 1, src_len) — 브로드캐스팅용
        """
        return (src != pad_idx).unsqueeze(1).unsqueeze(2)

    def make_trg_mask(self, trg, pad_idx: int):
        """
        두 가지 마스크를 AND로 결합:
        1. 패딩 마스크
        2. Causal 마스크 (미래 토큰 가리기): 하삼각 행렬
           예) 길이 4일 때:
               [[1,0,0,0],
                [1,1,0,0],
                [1,1,1,0],
                [1,1,1,1]]
        """
        B, T = trg.shape
        pad_mask  = (trg != pad_idx).unsqueeze(1).unsqueeze(2)   # (B,1,1,T)
        causal    = torch.tril(torch.ones(T, T, device=trg.device)).bool()  # (T,T)
        return pad_mask & causal   # (B, 1, T, T)

    def forward(self, src, trg, pad_idx: int):
        src_mask = self.make_src_mask(src, pad_idx)
        trg_mask = self.make_trg_mask(trg, pad_idx)

        enc_out = self.encoder(src, src_mask)
        dec_out = self.decoder(trg, enc_out, src_mask, trg_mask)

        # (B, trg_len, trg_vocab_size) — 각 위치의 다음 토큰 로짓
        return self.out_proj(dec_out)

    @torch.no_grad()
    def translate(self, src, src_vocab, trg_vocab, max_len: int = 50, device='cpu'):
        """
        Greedy Decoding: 학습된 모델로 실제 번역
        매 스텝마다 가장 확률 높은 토큰을 하나씩 선택
        """
        self.eval()
        src = src.to(device)
        src_mask = self.make_src_mask(src, src_vocab.pad_idx)
        enc_out  = self.encoder(src, src_mask)

        # 디코더 입력: <sos> 토큰으로 시작
        trg = torch.tensor([[trg_vocab.sos_idx]], device=device)

        for _ in range(max_len):
            trg_mask = self.make_trg_mask(trg, trg_vocab.pad_idx)
            dec_out  = self.decoder(trg, enc_out, src_mask, trg_mask)
            logits   = self.out_proj(dec_out[:, -1])   # 마지막 위치 로짓
            next_tok = logits.argmax(-1, keepdim=True)  # Greedy
            trg      = torch.cat([trg, next_tok], dim=1)

            if next_tok.item() == trg_vocab.eos_idx:
                break

        # <sos>, <eos> 제외하고 반환
        return trg_vocab.decode(trg[0].tolist())

    def count_params(self):
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable
