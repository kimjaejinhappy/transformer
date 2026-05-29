# train/supervised.py — 학습 루프 & 평가
#
# 논문: Attention Is All You Need (Vaswani et al., 2017)
# 태스크: 영어 → 독일어 기계번역 (Multi30k)

import os
import math
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim

import config


# ────────────────────────────────────────────────────────────
# 학습 / 평가 함수
# ────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, scheduler, criterion, pad_idx, device):
    model.train()
    total_loss = 0.0

    for src, trg in loader:
        src, trg = src.to(device), trg.to(device)

        # 디코더 입력: <sos> ~ 마지막 토큰 직전 (Teacher Forcing)
        # 디코더 정답: 첫 토큰 이후 ~ <eos>
        #
        # 예) trg = [<sos>, "die", "katze", "sitzt", <eos>]
        #     trg_in  = [<sos>, "die", "katze", "sitzt"]   ← 디코더 입력
        #     trg_out = ["die", "katze", "sitzt", <eos>]   ← 정답
        trg_in  = trg[:, :-1]
        trg_out = trg[:, 1:]

        optimizer.zero_grad()
        logits = model(src, trg_in, pad_idx)   # (B, trg_len, vocab)

        # 손실 계산: 배치×시퀀스 차원을 합쳐서 계산
        loss = criterion(
            logits.reshape(-1, logits.size(-1)),   # (B*trg_len, vocab)
            trg_out.reshape(-1)                    # (B*trg_len,)
        )
        loss.backward()

        # Gradient Clipping: exploding gradient 방지
        nn.utils.clip_grad_norm_(model.parameters(), config.CLIP)

        optimizer.step()
        scheduler.step()        # ← 논문대로 batch마다 LR 업데이트 (Noam schedule)
        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, criterion, pad_idx, device):
    model.eval()
    total_loss = 0.0

    for src, trg in loader:
        src, trg = src.to(device), trg.to(device)
        trg_in  = trg[:, :-1]
        trg_out = trg[:, 1:]
        logits  = model(src, trg_in, pad_idx)
        loss    = criterion(logits.reshape(-1, logits.size(-1)), trg_out.reshape(-1))
        total_loss += loss.item()

    return total_loss / len(loader)


def epoch_perplexity(loss: float) -> float:
    """
    Perplexity = exp(loss)
    번역 모델 성능 지표로 자주 씀.
    낮을수록 좋고, 완벽하면 1.0
    """
    return math.exp(min(loss, 100))


# ────────────────────────────────────────────────────────────
# 전체 학습 루프
# ────────────────────────────────────────────────────────────

def run_training(model, train_loader, val_loader, src_vocab, trg_vocab, device):
    os.makedirs(config.RUNS_DIR,  exist_ok=True)
    os.makedirs(config.PLOTS_DIR, exist_ok=True)

    pad_idx   = src_vocab.pad_idx
    # 패딩은 loss 계산 제외(ignore_index) + 논문의 라벨 스무딩 적용
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx, label_smoothing=config.LABEL_SMOOTHING)

    # 논문 Noam learning rate schedule:
    #   lr = d_model^-0.5 * min(step^-0.5, step * warmup^-1.5)
    # - base LR=1.0 → lr_lambda가 곧 절대 LR값을 반환 (LambdaLR는 base_lr × lambda)
    # - step은 'batch 1개 처리'(=optimizer.step 1회) 단위. train_one_epoch에서 호출.
    optimizer = optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)

    d_model = config.D_MODEL
    warmup  = config.WARMUP_STEPS
    def lr_lambda(step):
        step = max(step, 1)
        return (d_model ** -0.5) * min(step ** -0.5, step * warmup ** -1.5)
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    history   = {'train_loss': [], 'val_loss': [], 'train_ppl': [], 'val_ppl': [], 'lr': []}
    best_loss = float('inf')

    print(f'\n{"Epoch":>5} | {"Train Loss":>10} | {"Train PPL":>9} | {"Val Loss":>9} | {"Val PPL":>8} | {"LR(end)":>10}')
    print('-' * 72)

    for epoch in range(1, config.EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, criterion, pad_idx, device)
        val_loss   = evaluate(model, val_loader, criterion, pad_idx, device)
        # NOTE: scheduler.step()은 train_one_epoch 내부에서 batch마다 호출됨 (여기선 호출 X)

        train_ppl = epoch_perplexity(train_loss)
        val_ppl   = epoch_perplexity(val_loss)
        cur_lr    = scheduler.get_last_lr()[0]

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_ppl'].append(train_ppl)
        history['val_ppl'].append(val_ppl)
        history['lr'].append(cur_lr)

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), config.CHECKPOINT)

        print(f'{epoch:>5} | {train_loss:>10.4f} | {train_ppl:>9.2f} | {val_loss:>9.4f} | {val_ppl:>8.2f} | {cur_lr:>10.2e}')

    print('-' * 72)
    print(f'[train] 완료! 최저 Val Loss: {best_loss:.4f}  (PPL: {epoch_perplexity(best_loss):.2f})')
    print(f'[train] 체크포인트 저장: {config.CHECKPOINT}')
    return history


# ────────────────────────────────────────────────────────────
# 최종 테스트 (학습이 끝난 뒤 한 번)
# ────────────────────────────────────────────────────────────

def final_test(model, test_loader, src_vocab, device):
    """최저 검증 Loss 모델로 '테스트셋'을 단 한 번 평가.

    검증셋으로 모델(체크포인트)을 골랐으니, 진짜 일반화 성능은 테스트셋으로 측정한다.
    """
    pad_idx   = src_vocab.pad_idx
    # 테스트 Loss/PPL은 비교 편의를 위해 label smoothing 없이 측정
    # (스무딩을 켜면 loss가 인위적으로 높아져 PPL 해석이 어려워짐)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    test_loss = evaluate(model, test_loader, criterion, pad_idx, device)
    test_ppl  = epoch_perplexity(test_loss)
    print(f'\n[test] 최종 테스트 Loss: {test_loss:.4f}  (PPL: {test_ppl:.2f})')
    return test_loss, test_ppl


# ────────────────────────────────────────────────────────────
# BLEU 점수 (번역 품질 지표)
# ────────────────────────────────────────────────────────────

def _ngram_counts(tokens, n):
    """토큰 리스트에서 n-gram 빈도 Counter 반환"""
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def compute_bleu(hypotheses, references, max_n: int = 4) -> float:
    """corpus-level BLEU-4 (0~100).

    PPL은 '모델이 정답 토큰에 얼마나 높은 확률을 줬나'를 보지만,
    BLEU는 '실제 생성한 번역문이 정답과 n-gram이 얼마나 겹치나'를 봐서
    번역 품질에 더 직접적인 지표예요.

    Args:
        hypotheses: 모델 번역 결과 list[list[str]]
        references: 정답 list[list[str]]
    """
    clipped = [0] * max_n   # 정답과 겹친 n-gram 수 (clipping 적용)
    total   = [0] * max_n   # 생성한 n-gram 총 수
    hyp_len, ref_len = 0, 0

    for hyp, ref in zip(hypotheses, references):
        hyp_len += len(hyp)
        ref_len += len(ref)
        for n in range(1, max_n + 1):
            hyp_ng = _ngram_counts(hyp, n)
            ref_ng = _ngram_counts(ref, n)
            # Counter & Counter = 각 n-gram의 min 빈도 (= clipping)
            clipped[n - 1] += sum((hyp_ng & ref_ng).values())
            total[n - 1]   += sum(hyp_ng.values())

    # n-gram 정밀도 (분모 0 방지)
    precisions = []
    for c, t in zip(clipped, total):
        if t == 0:
            precisions.append(0.0)
        elif c == 0:
            precisions.append(1e-9)   # log(0) 방지용 smoothing
        else:
            precisions.append(c / t)

    if min(precisions) <= 0:
        geo_mean = 0.0
    else:
        geo_mean = math.exp(sum(math.log(p) for p in precisions) / max_n)

    # Brevity Penalty: 너무 짧은 번역에 패널티
    if hyp_len == 0:
        bp = 0.0
    elif hyp_len > ref_len:
        bp = 1.0
    else:
        bp = math.exp(1 - ref_len / hyp_len)

    return bp * geo_mean * 100


@torch.no_grad()
def evaluate_bleu(model, loader, src_vocab, trg_vocab, device, max_samples: int | None = None) -> float:
    """테스트셋을 greedy 디코딩으로 번역해 corpus BLEU-4 측정.

    translate()가 문장을 하나씩 처리해서 CPU에선 느릴 수 있어요.
    빠르게 확인하려면 max_samples로 표본 수를 제한하세요.
    """
    model.eval()
    hyps, refs = [], []

    for src, trg in loader:
        src = src.to(device)
        for i in range(src.size(0)):
            pred = model.translate(src[i:i + 1], src_vocab, trg_vocab, device=device)
            ref  = trg_vocab.decode(trg[i].tolist())   # 특수 토큰 제외
            hyps.append(pred.split())
            refs.append(ref.split())
            if max_samples and len(hyps) >= max_samples:
                break
        if max_samples and len(hyps) >= max_samples:
            break

    score = compute_bleu(hyps, refs)
    print(f'[test] BLEU-4: {score:.2f}  (문장 {len(hyps):,}개 기준)')
    return score


__all__ = [
    'train_one_epoch', 'evaluate', 'epoch_perplexity', 'run_training', 'final_test',
    'compute_bleu', 'evaluate_bleu',
]
