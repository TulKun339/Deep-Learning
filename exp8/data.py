# exp8：P132 课堂作业(2)——把语音随机拼接成字符串，用 LSTM + CTC 训练
# 数据复用 exp5 的《千字文》录音：recording_mapping.txt 里每条录音都有 original_text，
# 天然就是字符序列标签，不需要额外标注。
#
# 与 exp5 的区别：
#   1. 不再 Resize(80, 80)，保留梅尔谱的时间轴，做变长特征；
#   2. 标签不是一个 sentence_index，而是一串汉字（CTC 目标序列）；
#   3. 训练时随机抽 1~3 条录音，波形首尾拼接、文本也拼接，形成更长的字符串。
# exp5 的 features_cache 是定长 (1,80,80)，不能用于 CTC，这里新建 exp8/features_ctc。

import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import torch
import torchaudio
from torch.utils.data import Dataset

# 复用 exp5 的音频解码（webm 走 ffmpeg，wav/flac 走 soundfile 兜底）
_EXP5_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp5")
sys.path.append(_EXP5_DIR)  # 用 append，避免 exp5/model.py 覆盖 exp8/model.py
from dataset import decode_audio  # noqa: E402

MEL_BINS = 24        # 与 exp5 一致：24 组梅尔滤波器
FRAME_GAP = 5        # 拼接两条录音时插入的静音帧数

mel = torchaudio.transforms.MelSpectrogram(
    sample_rate=16000,
    n_fft=400,       # 25 ms 一帧
    hop_length=160,  # 10 ms 帧移
    n_mels=MEL_BINS,
)


def clean_text(text):
    """CTC 标签只保留汉字，去掉逗号、句号等标点"""
    return re.sub(r"[^\u4e00-\u9fff]", "", text)


def load_records(data_dir):
    """读取 recording_mapping.txt -> [{'path', 'sentence_index', 'text'}, ...]"""
    mapping_path = os.path.join(data_dir, "recording_mapping.txt")
    with open(mapping_path, encoding="utf-8") as f:
        raw = json.load(f)["recordings"]

    records = []
    for r in raw:
        path = os.path.join(data_dir, "recordings", r["audio_file"].replace("/", os.sep))
        if not os.path.exists(path):
            continue
        text = clean_text(r["original_text"])
        if text:
            records.append({"path": path, "sentence_index": r["sentence_index"], "text": text})
    return records


def build_vocab(records):
    """所有标签汉字 -> 1..N，0 留给 CTC blank"""
    chars = sorted({c for r in records for c in r["text"]})
    return {c: i + 1 for i, c in enumerate(chars)}, ["<blank>"] + chars


def load_feature(path):
    """一条录音 -> (MEL_BINS, T) 的 log 梅尔谱，时间轴长度随录音变化"""
    x = decode_audio(path)                      # (1, N)
    y = mel(x).clamp_min(1e-10).log()           # (1, MEL_BINS, T)
    return y[0]


def cache_path(path, cache_dir):
    """录音绝对路径 -> exp8 下的缓存文件名（只取 recordings/ 之后的相对路径）"""
    marker = os.sep + "recordings" + os.sep
    key = path.split(marker)[-1].replace(os.sep, "__")
    return os.path.join(cache_dir, key + ".pt")


def build_cache(records, cache_dir, workers=8):
    """首次运行把所有录音解码成变长特征存盘，后面的 epoch 直接读缓存"""
    os.makedirs(cache_dir, exist_ok=True)
    todo = [r for r in records if not os.path.exists(cache_path(r["path"], cache_dir))]
    if not todo:
        return 0

    def work(r):
        try:
            torch.save(load_feature(r["path"]), cache_path(r["path"], cache_dir))
            return True
        except Exception as e:                  # 个别损坏录音直接跳过
            print("跳过", r["path"], e)
            return False

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for ok in pool.map(work, todo):
            done += ok
            if done and done % 500 == 0:
                print(f"已缓存 {done}/{len(todo)}")
    return done


def keep_cached(records, cache_dir):
    """只保留成功缓存（可解码）的录音，避免训练时再碰到损坏文件"""
    return [r for r in records if os.path.exists(cache_path(r["path"], cache_dir))]


class QianziwenCTC(Dataset):
    """
    train=True 时每次随机抽 1~max_concat 条录音拼成一个样本；
    train=False 时按索引返回单条录音，保证验证/测试可复现。
    """

    def __init__(self, records, vocab, cache_dir, max_concat=1, train=True):
        self.records = records
        self.vocab = vocab
        self.cache_dir = cache_dir
        self.max_concat = max_concat if train else 1
        self.train = train

    def __len__(self):
        return len(self.records)

    def _feature(self, rec):
        path = cache_path(rec["path"], self.cache_dir)
        if not os.path.exists(path):
            torch.save(load_feature(rec["path"]), path)
        return torch.load(path)

    def __getitem__(self, idx):
        if self.train and self.max_concat > 1:
            k = random.randint(1, self.max_concat)
            recs = random.sample(self.records, k)
        else:
            recs = [self.records[idx]]

        feats = [self._feature(r) for r in recs]
        pieces = []
        for i, f in enumerate(feats):
            if i:
                # 录音之间插几帧静音，给 CTC 一点停顿/blank 的空间
                pieces.append(torch.full((MEL_BINS, FRAME_GAP), f.min()))
            pieces.append(f)
        x = torch.cat(pieces, dim=1)            # (MEL_BINS, T)
        x = (x - x.mean()) / (x.std() + 1e-5)   # 逐条归一化，CTC 更容易收敛

        text = "".join(r["text"] for r in recs)
        target = torch.tensor([self.vocab[c] for c in text], dtype=torch.long)
        return x, target, text


def collate_fn(batch):
    """把变长特征 padding 成一个 batch；同时过滤掉帧数不够的极端样本"""
    # 模型时间维有两次 MaxPool2d(2)，输出帧数约为 T//4，CTC 要求 >= 标签长度
    items = [it for it in batch if ((it[0].shape[1] // 2) // 2) >= len(it[1])]
    if not items:
        return None

    xs, ts, texts = zip(*items)
    lengths = torch.tensor([x.shape[1] for x in xs], dtype=torch.long)
    max_t = int(lengths.max())
    xb = torch.zeros(len(xs), 1, MEL_BINS, max_t)
    for i, x in enumerate(xs):
        xb[i, 0, :, : x.shape[1]] = x

    targets = torch.cat(ts)
    target_lengths = torch.tensor([len(t) for t in ts], dtype=torch.long)
    return xb, lengths, targets, target_lengths, list(texts)
