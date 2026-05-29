# data.py — Multi30k 데이터셋 준비 & 어휘 사전 구축
#
# Multi30k: Flickr 이미지 캡션 기반 영어-독일어 번역 데이터셋
#   - 학습: 29,000 문장 쌍
#   - 검증:  1,014 문장 쌍
#   - 테스트: 1,000 문장 쌍

import re
from collections import Counter
from torch.utils.data import Dataset, DataLoader
import torch

import config


# ────────────────────────────────────────────────────────────
# 1. 간단한 토크나이저
# ────────────────────────────────────────────────────────────

def tokenize(text: str) -> list[str]:
    """소문자 변환 + 구두점 분리 (spacy 없이 동작)"""
    text = text.lower().strip()
    # 구두점 앞뒤에 공백 삽입 후 split
    text = re.sub(r"([.,!?\"':;)(])", r" \1 ", text)
    return text.split()


# ────────────────────────────────────────────────────────────
# 2. 어휘 사전 (Vocabulary)
# ────────────────────────────────────────────────────────────

class Vocabulary:
    """
    단어 ↔ 인덱스 매핑 관리

    특수 토큰:
        <pad> : 패딩 (index 0)
        <sos> : 문장 시작 (index 1)
        <eos> : 문장 끝   (index 2)
        <unk> : 미등록 단어 (index 3)
    """
    def __init__(self):
        self.word2idx = {
            config.PAD_TOKEN: 0,
            config.SOS_TOKEN: 1,
            config.EOS_TOKEN: 2,
            config.UNK_TOKEN: 3,
        }
        self.idx2word = {v: k for k, v in self.word2idx.items()}

    def build(self, sentences: list[list[str]], min_freq: int = config.MIN_FREQ):
        """문장 리스트로 어휘 사전 구축"""
        counter = Counter(word for sent in sentences for word in sent)
        for word, freq in counter.items():
            if freq >= min_freq and word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word
        print(f'  어휘 크기: {len(self.word2idx):,}')

    def encode(self, tokens: list[str]) -> list[int]:
        """토큰 리스트 → 인덱스 리스트 (<sos>, <eos> 포함)"""
        unk = self.word2idx[config.UNK_TOKEN]
        return (
            [self.word2idx[config.SOS_TOKEN]]
            + [self.word2idx.get(t, unk) for t in tokens]
            + [self.word2idx[config.EOS_TOKEN]]
        )

    def decode(self, indices: list[int], skip_special: bool = True) -> str:
        """인덱스 리스트 → 문자열"""
        special = {0, 1, 2, 3} if skip_special else set()
        return ' '.join(
            self.idx2word.get(i, config.UNK_TOKEN)
            for i in indices if i not in special
        )

    def __len__(self):
        return len(self.word2idx)

    @property
    def pad_idx(self): return self.word2idx[config.PAD_TOKEN]
    @property
    def sos_idx(self): return self.word2idx[config.SOS_TOKEN]
    @property
    def eos_idx(self): return self.word2idx[config.EOS_TOKEN]


# ────────────────────────────────────────────────────────────
# 3. Multi30k 다운로드 & 파싱
# ────────────────────────────────────────────────────────────

def _download_multi30k():
    """
    torchtext의 Multi30k를 사용해요.
    torchtext가 없으면 직접 다운로드해요.
    """
    try:
        from torchtext.datasets import Multi30k
        from torchtext import data as tdata
        # torchtext 0.13+ API
        train_data = list(Multi30k(split='train',   language_pair=('en', 'de')))
        val_data   = list(Multi30k(split='valid',   language_pair=('en', 'de')))
        test_data  = list(Multi30k(split='test',    language_pair=('en', 'de')))
        return train_data, val_data, test_data
    except Exception:
        pass

    # torchtext 없을 때 직접 다운로드
    import urllib.request, os, gzip

    base = 'https://raw.githubusercontent.com/multi30k/dataset/master/data/task1/raw/'
    files = {
        'train.en': 'train.en.gz',
        'train.de': 'train.de.gz',
        'val.en':   'val.en.gz',
        'val.de':   'val.de.gz',
        'test.en':  'test_2016_flickr.en.gz',
        'test.de':  'test_2016_flickr.de.gz',
    }

    os.makedirs('./data/multi30k', exist_ok=True)
    for name, fname in files.items():
        out = f'./data/multi30k/{name}'
        if not os.path.exists(out):
            print(f'  다운로드 중: {fname}')
            urllib.request.urlretrieve(base + fname, out + '.gz')
            # encoding='utf-8' 필수: Windows 기본 인코딩(cp949)으로 쓰면
            # 독일어 움라우트(ü ä ö ß)에서 UnicodeEncodeError가 납니다.
            with gzip.open(out + '.gz', 'rb') as f_in, open(out, 'w', encoding='utf-8') as f_out:
                f_out.write(f_in.read().decode('utf-8'))

    def read_pairs(en_path, de_path):
        with open(en_path, encoding='utf-8') as fe, open(de_path, encoding='utf-8') as fd:
            return list(zip(fe.read().splitlines(), fd.read().splitlines()))

    return (
        read_pairs('./data/multi30k/train.en', './data/multi30k/train.de'),
        read_pairs('./data/multi30k/val.en',   './data/multi30k/val.de'),
        read_pairs('./data/multi30k/test.en',  './data/multi30k/test.de'),
    )


# ────────────────────────────────────────────────────────────
# 4. Dataset & DataLoader
# ────────────────────────────────────────────────────────────

class TranslationDataset(Dataset):
    def __init__(self, pairs, src_vocab: Vocabulary, trg_vocab: Vocabulary, max_len: int = config.MAX_LEN):
        self.samples = []
        for src_text, trg_text in pairs:
            src_tok = tokenize(src_text if isinstance(src_text, str) else src_text)
            trg_tok = tokenize(trg_text if isinstance(trg_text, str) else trg_text)
            if len(src_tok) == 0 or len(trg_tok) == 0:
                continue
            # max_len 초과 문장 제거 (<sos>/<eos> 포함 시 +2)
            if len(src_tok) + 2 > max_len or len(trg_tok) + 2 > max_len:
                continue
            self.samples.append((
                src_vocab.encode(src_tok),
                trg_vocab.encode(trg_tok),
            ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_fn(batch, pad_idx: int):
    """가변 길이 시퀀스를 패딩해서 배치로 묶기"""
    src_batch, trg_batch = zip(*batch)
    max_src = max(len(s) for s in src_batch)
    max_trg = max(len(t) for t in trg_batch)

    src_padded = torch.tensor(
        [s + [pad_idx] * (max_src - len(s)) for s in src_batch], dtype=torch.long
    )
    trg_padded = torch.tensor(
        [t + [pad_idx] * (max_trg - len(t)) for t in trg_batch], dtype=torch.long
    )
    return src_padded, trg_padded


def get_loaders():
    """어휘 사전 + DataLoader 반환"""
    print('[data] Multi30k 데이터셋 로드 중...')
    train_pairs, val_pairs, test_pairs = _download_multi30k()
    print(f'  학습: {len(train_pairs):,} | 검증: {len(val_pairs):,} | 테스트: {len(test_pairs):,}')

    # 토큰화
    def tok_pairs(pairs):
        return (
            [tokenize(en if isinstance(en, str) else en) for en, _ in pairs],
            [tokenize(de if isinstance(de, str) else de) for _, de in pairs],
        )

    train_src_tok, train_trg_tok = tok_pairs(train_pairs)

    # 어휘 사전 구축 (학습 데이터만 사용)
    print('[data] 어휘 사전 구축 중...')
    src_vocab = Vocabulary()
    trg_vocab = Vocabulary()
    print('  [SRC 영어]', end=' ')
    src_vocab.build(train_src_tok)
    print('  [TRG 독일어]', end=' ')
    trg_vocab.build(train_trg_tok)

    # Dataset 생성
    train_ds = TranslationDataset(train_pairs, src_vocab, trg_vocab)
    val_ds   = TranslationDataset(val_pairs,   src_vocab, trg_vocab)
    test_ds  = TranslationDataset(test_pairs,  src_vocab, trg_vocab)

    pad_idx = src_vocab.pad_idx
    _collate = lambda b: collate_fn(b, pad_idx)

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True,  collate_fn=_collate)
    val_loader   = DataLoader(val_ds,   batch_size=config.BATCH_SIZE, shuffle=False, collate_fn=_collate)
    test_loader  = DataLoader(test_ds,  batch_size=config.BATCH_SIZE, shuffle=False, collate_fn=_collate)

    print(f'[data] 완료! 학습 배치 수: {len(train_loader)}')
    return train_loader, val_loader, test_loader, src_vocab, trg_vocab
