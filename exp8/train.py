# exp8：P132 课堂作业(2)——LSTM + CTC 语音识别（随机拼接字符串）
# 数据：exp5 的《千字文》录音 + recording_mapping.txt 的文本标签
# 思路：训练时随机抽 1~3 条录音拼成长字符串，模型逐帧输出字符，CTCLoss 自己学对齐
#
# 用法（在 exp8 目录下）：
#   python train.py
#   python train.py ../exp5/千字文20261103
import os
import random
import sys
import time

import torch
from torch.utils.data import DataLoader

import data as D
from model import ConvBiLSTMCTC
from utils import edit_distance, greedy_decode

root = os.path.dirname(os.path.abspath(__file__))
data_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, "..", "exp5", "千字文20261103")
cache_dir = os.path.join(root, "features_ctc")   # 变长特征缓存，不能复用 exp5 的 80×80

# ---------- 超参数 ----------
max_concat = 3      # 训练时随机拼接 1~3 条录音
batch_size = 16
lr = 1e-3
epochs = 10

device = torch.device("cpu")
torch.manual_seed(0)
random.seed(0)

# ---------- 数据 ----------
records = D.load_records(data_dir)
print(f"录音 {len(records)} 条，文本 {len({r['sentence_index'] for r in records})} 段")

vocab, idx2char = D.build_vocab(records)
num_classes = len(idx2char)
print(f"字符集 {num_classes - 1} 类 + CTC blank = {num_classes} 类")

random.shuffle(records)
n_train = int(len(records) * 0.8)
train_records, val_records = records[:n_train], records[n_train:]

print("开始缓存变长梅尔谱（首次较慢，之后直接读缓存）...")
print("新缓存：", D.build_cache(train_records, cache_dir), "条")
print("新缓存：", D.build_cache(val_records, cache_dir), "条")

# 有少量 webm 本身损坏（ffmpeg 解不开），缓存会跳过它们，这里也要从数据集中去掉
before = len(train_records) + len(val_records)
train_records = D.keep_cached(train_records, cache_dir)
val_records = D.keep_cached(val_records, cache_dir)
if len(train_records) + len(val_records) < before:
    print(f"跳过无法解码的录音 {before - len(train_records) - len(val_records)} 条")
print(f"训练/验证：{len(train_records)} / {len(val_records)}")

train_set = D.QianziwenCTC(train_records, vocab, cache_dir, max_concat=max_concat, train=True)
val_set = D.QianziwenCTC(val_records, vocab, cache_dir, max_concat=1, train=False)
train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                          num_workers=0, collate_fn=D.collate_fn)
val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                        num_workers=0, collate_fn=D.collate_fn)

# ---------- 模型：Conv + BiLSTM + 逐帧分类 ----------
model = ConvBiLSTMCTC(num_classes=num_classes, n_mels=D.MEL_BINS).to(device)
print("参数量：", sum(p.numel() for p in model.parameters()))

# CTC：blank 固定为 0；zero_infinity 防止极端对齐出现 inf
criterion = torch.nn.CTCLoss(blank=0, zero_infinity=True)
optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.99))

save_path = os.path.join(root, "best_model.pth")


def save_checkpoint(state):
    torch.save({
        "state_dict": state,
        "idx2char": idx2char,
        "n_mels": D.MEL_BINS,
        "num_classes": num_classes,
    }, save_path)


def evaluate(loader):
    """贪心解码，返回 (CER, 整句准确率, 少量示例)"""
    model.eval()
    cer_num, cer_den, correct, total = 0, 0, 0, 0
    examples = []
    with torch.no_grad():
        for batch in loader:
            if batch is None:
                continue
            xb, lengths, targets, target_lengths, texts = batch
            log_probs, out_lengths = model(xb, lengths)
            offset = 0
            for i in range(xb.size(0)):
                ref = targets[offset:offset + target_lengths[i]].tolist()
                offset += target_lengths[i]
                pred = greedy_decode(log_probs[i, :out_lengths[i]].argmax(-1).tolist())
                cer_num += edit_distance(pred, ref)
                cer_den += len(ref)
                correct += int(pred == ref)
                total += 1
                if len(examples) < 2:
                    examples.append(("".join(idx2char[j] for j in pred), texts[i]))
    return cer_num / max(cer_den, 1), correct / max(total, 1), examples


# ---------- 训练 ----------
best_cer = 1.0
best_state = None
for epoch in range(1, epochs + 1):
    model.train()
    total_loss, n = 0.0, 0
    t0 = time.time()

    for step, batch in enumerate(train_loader, 1):
        if batch is None:
            continue
        xb, lengths, targets, target_lengths, _ = batch

        optimizer.zero_grad()
        log_probs, out_lengths = model(xb, lengths)   # (B, T', C)
        # CTCLoss 要求 (T, B, C)
        loss = criterion(log_probs.transpose(0, 1), targets, out_lengths, target_lengths)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        total_loss += loss.item() * xb.size(0)
        n += xb.size(0)
        if step % 100 == 0:
            print(f"  batch {step:4d}  loss={loss.item():.4f}")

    cer, sent_acc, examples = evaluate(val_loader)

    if cer < best_cer:
        best_cer = cer
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        save_checkpoint(best_state)   # 每个 epoch 变好就存，避免中途中断白跑

    print(f"epoch {epoch:2d}  loss={total_loss / max(n, 1):.4f}  "
          f"val_CER={cer:.4f}  val_sent_acc={sent_acc:.4f}  "
          f"用时 {time.time() - t0:.1f}s")
    for hyp, ref in examples:
        print(f"  预测：{hyp}    正确：{ref}")

# ---------- 保存 ----------
if best_state is None:      # 极端情况下 CER 一直没改善
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
save_checkpoint(best_state)
print(f"最佳 CER {best_cer:.4f}，模型已保存到 {save_path}")
