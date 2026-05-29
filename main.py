# main.py — 실행 진입점
#
# 사용법:
#   python main.py              # 처음부터 학습
#   python main.py --eval-only  # 저장된 모델로 번역 결과만 확인

import os
import argparse
import torch

import config
from train.data       import get_loaders
from train.supervised import run_training, final_test, evaluate_bleu
from train.visualize  import plot_history, show_translations, plot_attention
from models.transformer import Transformer


def main(eval_only: bool = False):
    # ── 디바이스 ──────────────────────────────────────────────
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[main] 디바이스: {device}')
    if torch.cuda.is_available():
        print(f'[main] GPU: {torch.cuda.get_device_name(0)}')

    os.makedirs(config.RUNS_DIR,  exist_ok=True)
    os.makedirs(config.PLOTS_DIR, exist_ok=True)

    # ── 데이터 ────────────────────────────────────────────────
    train_loader, val_loader, test_loader, src_vocab, trg_vocab = get_loaders()

    # ── 모델 ──────────────────────────────────────────────────
    model = Transformer(
        src_vocab_size=len(src_vocab),
        trg_vocab_size=len(trg_vocab),
    ).to(device)

    total, trainable = model.count_params()
    print(f'[main] 파라미터 수: {total:,} (학습 가능: {trainable:,})')

    # ── 학습 or 평가 ──────────────────────────────────────────
    if eval_only:
        if not os.path.exists(config.CHECKPOINT):
            raise FileNotFoundError(f'체크포인트를 찾을 수 없어요: {config.CHECKPOINT}')
        model.load_state_dict(torch.load(config.CHECKPOINT, map_location=device))
        print(f'[main] 체크포인트 로드: {config.CHECKPOINT}')
    else:
        history = run_training(model, train_loader, val_loader, src_vocab, trg_vocab, device)
        plot_history(history)
        model.load_state_dict(torch.load(config.CHECKPOINT, map_location=device))

    # ── 최종 테스트셋 평가 ────────────────────────────────────
    final_test(model, test_loader, src_vocab, device)            # Loss / PPL
    evaluate_bleu(model, test_loader, src_vocab, trg_vocab, device)  # BLEU-4

    # ── 결과 확인 ─────────────────────────────────────────────
    show_translations(model, test_loader, src_vocab, trg_vocab, device)

    # Cross-Attention 시각화 (예시 문장)
    plot_attention(model, src_vocab, trg_vocab,
                   sentence="a man is walking in the park",
                   device=device)

    print(f'\n[main] 완료! 결과는 {config.PLOTS_DIR}/ 폴더에 저장됐어요.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--eval-only', action='store_true')
    args = parser.parse_args()
    main(eval_only=args.eval_only)
