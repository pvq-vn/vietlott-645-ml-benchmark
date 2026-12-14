"""Các mô hình Học sâu PyTorch (tối ưu chạy CPU) cho Giai đoạn 3B của Vietlott Mega 6/45:
1. Sequence LSTM (SequenceLSTMModel): nhận cửa sổ W kỳ quay liền trước kích thước (W, 45)
2. Tabular MLP (TabularMLPModel): nhận đúng 228 đặc trưng nhân quả của Giai đoạn 3

Cả hai mô hình đều xuất đồng thời 45 logits và huấn luyện bằng hàm mất mát BCEWithLogitsLoss,
dùng AdamW + gradient clipping + Early Stopping theo Validation Log Loss.
"""

from __future__ import annotations

import copy
import math
import random
import time
from typing import Any

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from src.config import N_NUMBERS
from src.models.base import BaseLotteryModel


def set_reproducible_seed(seed: int) -> None:
    """Cố định toàn bộ bộ sinh số ngẫu nhiên (Python, NumPy, PyTorch) để tái lập kết quả."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_prior_logit_bias(y_train: np.ndarray) -> float:
    """Tính giá trị log-odds tiên nghiệm ln(p / (1 - p)) từ tỷ lệ bóng xuất hiện trên tập Train.

    Tại sao khởi tạo bias lớp đầu ra bằng giá trị này?
    - Trong Mega 6/45, mỗi bóng chỉ xuất hiện với tỷ lệ p ≈ 6/45 ≈ 0.1333.
    - Nếu để bias khởi đầu bằng 0 (xác suất 0.50), mạng phải tốn rất nhiều bước cập nhật
      chỉ để kéo xác suất về gần 0.1333.
    - Khởi tạo bias = ln(p / (1 - p)) ≈ -1.8718 giúp mạng bắt đầu ngay ở điểm hiệu chuẩn
      hợp lý và học nhanh, ổn định hơn nhiều trên CPU.
    """
    positive_rate = float(np.mean(y_train))
    clipped_rate = min(max(positive_rate, 1e-6), 1.0 - 1e-6)
    return math.log(clipped_rate / (1.0 - clipped_rate))


def build_causal_sequence_windows(
    y_all: np.ndarray,
    window_size: int,
    start_idx: int,
    end_idx: int,
) -> np.ndarray:
    """Tạo tập cửa sổ chuỗi nhân quả cho các kỳ từ start_idx đến end_idx - 1.

    Với mỗi kỳ t trong [start_idx, end_idx):
    - Cửa sổ đầu vào là W kỳ quay liền trước: y_all[t - W : t], kích thước (W, 45).
    - Tuyệt đối không chứa kỳ t hay bất kỳ kỳ tương lai nào (> t) -> chống rò rỉ dữ liệu 100%.
    """
    label_matrix = np.asarray(y_all, dtype=np.float32)
    if label_matrix.ndim != 2 or label_matrix.shape[1] != N_NUMBERS:
        raise ValueError(f"Expected y_all shape (T, {N_NUMBERS}), got {label_matrix.shape}")
    if window_size <= 0:
        raise ValueError(f"window_size must be > 0, got {window_size}")
    if start_idx < window_size:
        raise ValueError(
            f"start_idx ({start_idx}) must be >= window_size ({window_size}) to avoid padding."
        )
    if end_idx <= start_idx or end_idx > label_matrix.shape[0]:
        raise ValueError(
            f"Invalid slice [{start_idx}, {end_idx}) for dataset of length {label_matrix.shape[0]}"
        )

    sample_count = end_idx - start_idx
    sequence_windows = np.empty((sample_count, window_size, N_NUMBERS), dtype=np.float32)

    for offset, draw_index in enumerate(range(start_idx, end_idx)):
        # Lấy đúng W kỳ lịch sử [draw_index - window_size, draw_index - 1]
        sequence_windows[offset] = label_matrix[draw_index - window_size : draw_index]

    return sequence_windows


class SequenceLSTMNet(nn.Module):
    """Kiến trúc mạng PyTorch LSTM 1 tầng đơn giản: LSTM(45 -> H) -> Dropout -> Linear(H -> 45)."""

    def __init__(
        self,
        hidden_size: int = 32,
        dropout: float = 0.4,
        prior_bias: float = -1.8718,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=N_NUMBERS,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(p=dropout)
        self.output_layer = nn.Linear(hidden_size, N_NUMBERS)
        nn.init.constant_(self.output_layer.bias, prior_bias)

    def forward(self, sequence_batch: torch.Tensor) -> torch.Tensor:
        """Nhận tensor (batch, W, 45) và trả về 45 logits cho từng mẫu."""
        lstm_outputs, _ = self.lstm(sequence_batch)
        # Chỉ lấy vector trạng thái ẩn ở bước thời gian cuối cùng (kỳ t - 1)
        last_step_hidden = lstm_outputs[:, -1, :]
        dropped_hidden = self.dropout(last_step_hidden)
        logits = self.output_layer(dropped_hidden)
        return logits


class TabularMLPNet(nn.Module):
    """Kiến trúc mạng PyTorch MLP cho 228 đặc trưng dạng bảng:
    Linear -> LayerNorm -> ReLU -> Dropout -> (tầng ẩn 2 nếu có) -> Linear(..., 45).
    """

    def __init__(
        self,
        input_dim: int,
        hidden_size: int = 64,
        num_hidden_layers: int = 1,
        dropout: float = 0.4,
        prior_bias: float = -1.8718,
    ) -> None:
        super().__init__()
        if num_hidden_layers not in (1, 2):
            raise ValueError(f"num_hidden_layers must be 1 or 2, got {num_hidden_layers}")

        layers: list[nn.Module] = [
            nn.Linear(input_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(p=dropout),
        ]

        last_hidden_dim = hidden_size
        if num_hidden_layers == 2:
            second_hidden_dim = max(16, hidden_size // 2)
            layers.append(nn.Linear(hidden_size, second_hidden_dim))
            layers.append(nn.LayerNorm(second_hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=dropout))
            last_hidden_dim = second_hidden_dim

        self.feature_encoder = nn.Sequential(*layers)
        self.output_layer = nn.Linear(last_hidden_dim, N_NUMBERS)
        nn.init.constant_(self.output_layer.bias, prior_bias)

    def forward(self, feature_batch: torch.Tensor) -> torch.Tensor:
        """Nhận tensor đặc trưng (batch, 228) và trả về 45 logits cho từng mẫu."""
        hidden_representation = self.feature_encoder(feature_batch)
        logits = self.output_layer(hidden_representation)
        return logits


def _train_torch_network(
    network: nn.Module,
    X_train_array: np.ndarray,
    y_train_array: np.ndarray,
    X_val_array: np.ndarray,
    y_val_array: np.ndarray,
    lr: float,
    weight_decay: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
    grad_clip_norm: float,
    use_early_stopping: bool,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Vòng lặp huấn luyện tối ưu trên CPU: nạp toàn bộ tensor lên RAM và cắt mini-batch trực tiếp."""
    network.to(device)
    loss_function = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(network.parameters(), lr=lr, weight_decay=weight_decay)

    X_train_tensor = torch.tensor(X_train_array, dtype=torch.float32, device=device)
    y_train_tensor = torch.tensor(y_train_array, dtype=torch.float32, device=device)
    X_val_tensor = torch.tensor(X_val_array, dtype=torch.float32, device=device)
    y_val_tensor = torch.tensor(y_val_array, dtype=torch.float32, device=device)

    train_count = X_train_tensor.shape[0]
    train_loss_history: list[float] = []
    val_loss_history: list[float] = []

    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dict = copy.deepcopy(network.state_dict())
    epochs_without_improvement = 0

    start_time = time.perf_counter()

    for epoch_number in range(1, max_epochs + 1):
        # Xáo trộn chỉ số các mẫu Train trong từng epoch bằng bộ sinh riêng cố định seed
        shuffle_generator = torch.Generator()
        shuffle_generator.manual_seed(seed + epoch_number * 1009)
        shuffled_indices = torch.randperm(train_count, generator=shuffle_generator)

        network.train()
        for batch_start in range(0, train_count, batch_size):
            batch_indices = shuffled_indices[batch_start : batch_start + batch_size]
            batch_inputs = X_train_tensor[batch_indices]
            batch_targets = y_train_tensor[batch_indices]

            optimizer.zero_grad()
            batch_logits = network(batch_inputs)
            batch_loss = loss_function(batch_logits, batch_targets)
            batch_loss.backward()
            if grad_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(network.parameters(), max_norm=grad_clip_norm)
            optimizer.step()

        # Đánh giá không tính đạo hàm trên cả Train và Val để vẽ đường cong học tập trung thực
        network.eval()
        with torch.no_grad():
            train_eval_logits = network(X_train_tensor)
            train_epoch_loss = float(loss_function(train_eval_logits, y_train_tensor).item())

            val_eval_logits = network(X_val_tensor)
            val_epoch_loss = float(loss_function(val_eval_logits, y_val_tensor).item())

        train_loss_history.append(train_epoch_loss)
        val_loss_history.append(val_epoch_loss)

        if val_epoch_loss < best_val_loss - 1e-7:
            best_val_loss = val_epoch_loss
            best_epoch = epoch_number
            best_state_dict = copy.deepcopy(network.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if use_early_stopping and epochs_without_improvement >= patience:
            break

    # Với bản Tuned: khôi phục trọng số tại epoch có Validation Log Loss thấp nhất.
    # Với bản Overfit Diagnostic (use_early_stopping=False): giữ nguyên trọng số cuối để thấy rõ quá khớp.
    if use_early_stopping:
        network.load_state_dict(best_state_dict)

    fit_time_sec = time.perf_counter() - start_time
    return {
        "train_loss_history": train_loss_history,
        "val_loss_history": val_loss_history,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "epochs_ran": len(train_loss_history),
        "fit_time_sec": fit_time_sec,
    }


def _predict_torch_network(
    network: nn.Module,
    X_array: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Chạy suy luận mạng PyTorch trên CPU và chuyển logits sang xác suất qua hàm Sigmoid."""
    network.eval()
    input_tensor = torch.tensor(X_array, dtype=torch.float32, device=device)
    with torch.no_grad():
        logits = network(input_tensor)
        probabilities = torch.sigmoid(logits).cpu().numpy().astype(np.float64)
    return probabilities


class SequenceLSTMModel(BaseLotteryModel):
    """Mô hình Sequence LSTM đa nhãn nhận chuỗi W kỳ quay gần nhất (kích thước W x 45)."""

    name = "Sequence LSTM (PyTorch)"
    group = "Deep Learning"

    def __init__(
        self,
        window_size: int = 20,
        hidden_size: int = 32,
        dropout: float = 0.4,
        weight_decay: float = 1e-2,
        lr: float = 1e-3,
        batch_size: int = 64,
        max_epochs: int = 60,
        patience: int = 8,
        grad_clip_norm: float = 1.0,
        use_early_stopping: bool = True,
        seed: int = 42,
    ) -> None:
        self.window_size = int(window_size)
        self.hidden_size = int(hidden_size)
        self.dropout = float(dropout)
        self.weight_decay = float(weight_decay)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.grad_clip_norm = float(grad_clip_norm)
        self.use_early_stopping = bool(use_early_stopping)
        self.seed = int(seed)
        self.device = torch.device("cpu")

        self.network_: SequenceLSTMNet | None = None
        self.history_: dict[str, Any] = {}
        self.fit_time_sec_: float = 0.0

    def get_params(self) -> dict[str, Any]:
        return {
            "window_size": self.window_size,
            "hidden_size": self.hidden_size,
            "dropout": self.dropout,
            "weight_decay": self.weight_decay,
            "lr": self.lr,
            "batch_size": self.batch_size,
            "max_epochs": self.max_epochs,
            "patience": self.patience,
            "use_early_stopping": self.use_early_stopping,
            "seed": self.seed,
        }

    def fit(
        self,
        X_train_seq: np.ndarray,
        y_train: np.ndarray,
        X_val_seq: np.ndarray,
        y_val: np.ndarray,
    ) -> "SequenceLSTMModel":
        """Huấn luyện mạng LSTM trên tập cửa sổ Train và theo dõi Validation Log Loss."""
        set_reproducible_seed(self.seed)
        prior_bias = compute_prior_logit_bias(y_train)
        self.network_ = SequenceLSTMNet(
            hidden_size=self.hidden_size,
            dropout=self.dropout,
            prior_bias=prior_bias,
        )
        self.history_ = _train_torch_network(
            network=self.network_,
            X_train_array=X_train_seq,
            y_train_array=y_train,
            X_val_array=X_val_seq,
            y_val_array=y_val,
            lr=self.lr,
            weight_decay=self.weight_decay,
            batch_size=self.batch_size,
            max_epochs=self.max_epochs,
            patience=self.patience,
            grad_clip_norm=self.grad_clip_norm,
            use_early_stopping=self.use_early_stopping,
            seed=self.seed,
            device=self.device,
        )
        self.fit_time_sec_ = float(self.history_["fit_time_sec"])
        return self

    def predict_proba(self, X_seq: np.ndarray) -> np.ndarray:
        """Dự đoán xác suất xuất hiện cho 45 quả bóng từ chuỗi đầu vào kích thước (N, W, 45)."""
        if self.network_ is None:
            raise RuntimeError("Model must be fitted before predict_proba.")
        raw_probs = _predict_torch_network(self.network_, X_seq, self.device)
        return self._validate_probs(raw_probs)


class TabularMLPModel(BaseLotteryModel):
    """Mô hình Tabular MLP đa nhãn nhận 228 đặc trưng nhân quả kèm StandardScaler chỉ fit trên Train."""

    name = "Tabular MLP (PyTorch)"
    group = "Deep Learning"

    def __init__(
        self,
        hidden_size: int = 64,
        num_hidden_layers: int = 1,
        dropout: float = 0.4,
        weight_decay: float = 1e-2,
        lr: float = 1e-3,
        batch_size: int = 64,
        max_epochs: int = 60,
        patience: int = 8,
        grad_clip_norm: float = 1.0,
        use_early_stopping: bool = True,
        seed: int = 42,
    ) -> None:
        self.hidden_size = int(hidden_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.dropout = float(dropout)
        self.weight_decay = float(weight_decay)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.grad_clip_norm = float(grad_clip_norm)
        self.use_early_stopping = bool(use_early_stopping)
        self.seed = int(seed)
        self.device = torch.device("cpu")

        self.scaler_: StandardScaler | None = None
        self.network_: TabularMLPNet | None = None
        self.history_: dict[str, Any] = {}
        self.fit_time_sec_: float = 0.0

    def get_params(self) -> dict[str, Any]:
        return {
            "hidden_size": self.hidden_size,
            "num_hidden_layers": self.num_hidden_layers,
            "dropout": self.dropout,
            "weight_decay": self.weight_decay,
            "lr": self.lr,
            "batch_size": self.batch_size,
            "max_epochs": self.max_epochs,
            "patience": self.patience,
            "use_early_stopping": self.use_early_stopping,
            "seed": self.seed,
        }

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> "TabularMLPModel":
        """Chuẩn hóa đặc trưng chỉ trên Train rồi huấn luyện mạng MLP đa nhãn."""
        set_reproducible_seed(self.seed)

        # Chống rò rỉ dữ liệu: StandardScaler chỉ được fit trên X_train
        self.scaler_ = StandardScaler()
        X_train_scaled = self.scaler_.fit_transform(X_train).astype(np.float32)
        X_val_scaled = self.scaler_.transform(X_val).astype(np.float32)

        prior_bias = compute_prior_logit_bias(y_train)
        input_dim = X_train_scaled.shape[1]
        self.network_ = TabularMLPNet(
            input_dim=input_dim,
            hidden_size=self.hidden_size,
            num_hidden_layers=self.num_hidden_layers,
            dropout=self.dropout,
            prior_bias=prior_bias,
        )
        self.history_ = _train_torch_network(
            network=self.network_,
            X_train_array=X_train_scaled,
            y_train_array=y_train,
            X_val_array=X_val_scaled,
            y_val_array=y_val,
            lr=self.lr,
            weight_decay=self.weight_decay,
            batch_size=self.batch_size,
            max_epochs=self.max_epochs,
            patience=self.patience,
            grad_clip_norm=self.grad_clip_norm,
            use_early_stopping=self.use_early_stopping,
            seed=self.seed,
            device=self.device,
        )
        self.fit_time_sec_ = float(self.history_["fit_time_sec"])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Chuẩn hóa đầu vào bằng scaler của tập Train rồi dự đoán xác suất 45 bóng."""
        if self.network_ is None or self.scaler_ is None:
            raise RuntimeError("Model must be fitted before predict_proba.")
        X_scaled = self.scaler_.transform(X).astype(np.float32)
        raw_probs = _predict_torch_network(self.network_, X_scaled, self.device)
        return self._validate_probs(raw_probs)
