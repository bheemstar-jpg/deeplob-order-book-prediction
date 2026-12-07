import torch
import torch.nn as nn


class DeepLOB(nn.Module):
    """CNN + Inception + LSTM (Zhang, Zohren, Roberts 2019).
    use_lstm=False gives the CNN-only ablation (global average pool over time)."""

    def __init__(self, n_classes=3, use_lstm=True):
        super().__init__()
        self.use_lstm = use_lstm
        act = lambda: nn.LeakyReLU(0.01)
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, (1, 2), stride=(1, 2)), act(), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, (4, 1), padding="same"), act(), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, (4, 1), padding="same"), act(), nn.BatchNorm2d(32))
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 32, (1, 2), stride=(1, 2)), act(), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, (4, 1), padding="same"), act(), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, (4, 1), padding="same"), act(), nn.BatchNorm2d(32))
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 32, (1, 10)), act(), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, (4, 1), padding="same"), act(), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, (4, 1), padding="same"), act(), nn.BatchNorm2d(32))
        self.inc1 = nn.Sequential(nn.Conv2d(32, 64, (1, 1), padding="same"), act(), nn.BatchNorm2d(64),
                                  nn.Conv2d(64, 64, (3, 1), padding="same"), act(), nn.BatchNorm2d(64))
        self.inc2 = nn.Sequential(nn.Conv2d(32, 64, (1, 1), padding="same"), act(), nn.BatchNorm2d(64),
                                  nn.Conv2d(64, 64, (5, 1), padding="same"), act(), nn.BatchNorm2d(64))
        self.inc3 = nn.Sequential(nn.MaxPool2d((3, 1), stride=(1, 1), padding=(1, 0)),
                                  nn.Conv2d(32, 64, (1, 1), padding="same"), act(), nn.BatchNorm2d(64))
        if use_lstm:
            self.lstm = nn.LSTM(192, 64, batch_first=True)
            self.fc = nn.Linear(64, n_classes)
        else:
            self.fc = nn.Linear(192, n_classes)

    def forward(self, x):                      # x: (B, T, 40)
        x = x.unsqueeze(1)                     # (B, 1, T, 40)
        x = self.conv3(self.conv2(self.conv1(x)))
        x = torch.cat([self.inc1(x), self.inc2(x), self.inc3(x)], dim=1)  # (B,192,T,1)
        x = x.squeeze(-1).permute(0, 2, 1)     # (B, T, 192)
        if self.use_lstm:
            return self.fc(self.lstm(x)[0][:, -1])
        return self.fc(x.mean(1))


class MLP(nn.Module):
    def __init__(self, window=100, n_classes=3, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(window * 40, hidden), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(hidden, 64), nn.ReLU(), nn.Linear(64, n_classes))

    def forward(self, x):
        return self.net(x.flatten(1))


class Logistic(nn.Module):
    """Multinomial logistic regression on the flattened window."""

    def __init__(self, window=100, n_classes=3):
        super().__init__()
        self.fc = nn.Linear(window * 40, n_classes)

    def forward(self, x):
        return self.fc(x.flatten(1))


class LSTMOnly(nn.Module):
    """Sequence model without the convolutional feature extractor."""

    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(40, 64, batch_first=True)
        self.fc = nn.Linear(64, 3)

    def forward(self, x):
        return self.fc(self.lstm(x)[0][:, -1])


def build(name, window=100):
    return {
        "deeplob": DeepLOB,
        "cnn_only": lambda: DeepLOB(use_lstm=False),
        "lstm_only": LSTMOnly,
        "mlp": lambda: MLP(window),
        "logreg": lambda: Logistic(window),
    }[name]()
