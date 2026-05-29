# train/visualize.py — 학습 곡선 · 번역 예시 · Cross-Attention Map 시각화

import os
import torch
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'

import config


# ────────────────────────────────────────────────────────────
# 학습 곡선
# ────────────────────────────────────────────────────────────

def plot_history(history):
    epochs = range(1, len(history['train_loss']) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(epochs, history['train_loss'], label='Train', color='steelblue')
    ax1.plot(epochs, history['val_loss'],   label='Val',   color='tomato', linestyle='--')
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss (CrossEntropy)')
    ax1.set_title('Loss'); ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(epochs, history['train_ppl'], label='Train', color='steelblue')
    ax2.plot(epochs, history['val_ppl'],   label='Val',   color='tomato', linestyle='--')
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('Perplexity')
    ax2.set_title('Perplexity (lower is better)'); ax2.legend(); ax2.grid(alpha=0.3)

    plt.suptitle('Transformer (Attention Is All You Need) — En→De Translation', fontsize=12)
    plt.tight_layout()

    path = os.path.join(config.PLOTS_DIR, 'history.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    print(f'[viz] 학습 곡선 저장: {path}')
    plt.show()


# ────────────────────────────────────────────────────────────
# 번역 예시 출력
# ────────────────────────────────────────────────────────────

def show_translations(model, test_loader, src_vocab, trg_vocab, device, n=8):
    """테스트셋 샘플 번역 결과 출력"""
    model.load_state_dict(torch.load(config.CHECKPOINT, map_location=device))
    model.eval()

    src_batch, trg_batch = next(iter(test_loader))
    print('\n' + '='*65)
    print(f'{"번역 예시":^65}')
    print('='*65)

    for i in range(min(n, src_batch.size(0))):
        src_sent = src_vocab.decode(src_batch[i].tolist())
        trg_sent = trg_vocab.decode(trg_batch[i].tolist())
        pred     = model.translate(src_batch[i:i+1], src_vocab, trg_vocab, device=device)

        print(f'[영어 입력]  {src_sent}')
        print(f'[독일어 정답] {trg_sent}')
        print(f'[모델 번역]  {pred}')
        print('-'*65)


# ────────────────────────────────────────────────────────────
# Cross-Attention Map
# ────────────────────────────────────────────────────────────

def plot_attention(model, src_vocab, trg_vocab, sentence: str, device):
    """
    Cross-Attention 가중치 시각화
    '입력 영어 단어'와 '출력 독일어 단어' 사이의 연관성을 히트맵으로 표시
    """
    from train.data import tokenize

    model.eval()
    src_tok  = tokenize(sentence)
    src_idx  = torch.tensor([src_vocab.encode(src_tok)], device=device)
    src_mask = model.make_src_mask(src_idx, src_vocab.pad_idx)
    enc_out  = model.encoder(src_idx, src_mask)

    # Greedy decoding하면서 마지막 Decoder 레이어의 cross-attention 저장
    attn_weights = []

    def hook(module, inp, out):
        # cross-attention forward 호출 시 attention score 캡처
        q, k = inp[0], inp[1]
        B, H = q.size(0), module.n_heads
        d_k  = module.d_k
        Q = module.W_q(q).reshape(B,-1,H,d_k).transpose(1,2)
        K = module.W_k(k).reshape(B,-1,H,d_k).transpose(1,2)
        s = (Q @ K.transpose(-2,-1)) * module.scale
        attn_weights.append(s.softmax(dim=-1).detach().cpu())

    handle = model.decoder.layers[-1].cross_attn.register_forward_hook(hook)

    with torch.no_grad():
        translation = model.translate(src_idx, src_vocab, trg_vocab, device=device)

    handle.remove()

    if not attn_weights:
        print('Attention 가중치를 추출하지 못했어요.')
        return

    # 헤드 평균 (n_heads, trg_len, src_len) → (trg_len, src_len)
    attn = attn_weights[-1][0].mean(0).numpy()

    trg_tokens = translation.split()
    src_tokens = src_tok

    # 크기 맞추기
    attn = attn[:len(trg_tokens), :len(src_tokens)]

    fig, ax = plt.subplots(figsize=(max(6, len(src_tokens)), max(4, len(trg_tokens))))
    im = ax.imshow(attn, cmap='Blues')
    ax.set_xticks(range(len(src_tokens))); ax.set_xticklabels(src_tokens, rotation=45, ha='right')
    ax.set_yticks(range(len(trg_tokens))); ax.set_yticklabels(trg_tokens)
    ax.set_xlabel('Source (English)'); ax.set_ylabel('Target (German)')
    ax.set_title(f'Cross-Attention Map\n"{sentence}"')
    plt.colorbar(im)
    plt.tight_layout()

    path = os.path.join(config.PLOTS_DIR, 'attention_map.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    print(f'[viz] Attention Map 저장: {path}')
    plt.show()


__all__ = ['plot_history', 'show_translations', 'plot_attention']
