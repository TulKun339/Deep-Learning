# exp8：Conv + BiLSTM + CTC
# 以 exp7 的 ConvBiLSTMNet 为底稿：
#   - 保留两层 Conv + MaxPool 和双向 LSTM；
#   - 输入从固定 (B,1,80,80) 改成变长梅尔谱 (B,1,MEL_BINS,T)；
#   - 不再取 LSTM 末态做整段分类，而是每个时间帧输出一个字符概率，交给 CTCLoss。
import torch.nn as nn


class ConvBiLSTMCTC(nn.Module):
    def __init__(self, num_classes, n_mels=24, hidden_size=128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),                    # 频率、时间各减半
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),                    # 再减半：时间维共缩小 4 倍
        )
        # 特征图 (B, 32, n_mels/4, T/4)：把时间轴当序列，每帧特征 32*(n_mels/4)
        lstm_in = 32 * (n_mels // 4)
        self.lstm = nn.LSTM(
            input_size=lstm_in,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        # 每一帧输出字符集大小 + blank，而不是整段一个类别
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    @staticmethod
    def out_lengths(lengths):
        """输入帧数 -> 卷积池化后的帧数（两次 MaxPool2d(2)，逐次向下取整）"""
        return (lengths // 2) // 2

    def forward(self, x, lengths):
        x = self.features(x)                        # (B, 32, n_mels/4, T/4)
        x = x.permute(0, 3, 1, 2).flatten(2)        # (B, T/4, 32*n_mels/4)
        x, _ = self.lstm(x)                         # (B, T/4, hidden*2)
        logits = self.classifier(x)                 # (B, T/4, num_classes)
        return logits.log_softmax(dim=-1), self.out_lengths(lengths)
