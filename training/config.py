from dataclasses import dataclass

@dataclass
class TrainingConfig:
    model_name: str = "vinai/phobert-base"
    num_classes: int = 3

    # ⚡ TỐI ƯU CUỐI CÙNG
    batch_size: int = 16
    learning_rate: float = 3e-5  # Tăng nhẹ learning rate
    epochs: int = 8  # Giảm epochs để tránh overfitting
    warmup_steps: int = 100
    max_grad_norm: float = 1.0

    max_length: int = 128  # Giảm max_length để training nhanh hơn
    train_size: float = 0.7
    val_size: float = 0.15
    test_size: float = 0.15

    output_dir: str = "./models/saved_models"
    logging_dir: str = "./logs"

    # THÊM CẤU HÌNH QUAN TRỌNG
    gradient_accumulation_steps: int = 1
    weight_decay: float = 0.01
    patience: int = 3  # Giảm patience
    dropout_rate: float = 0.3  # Tăng dropout