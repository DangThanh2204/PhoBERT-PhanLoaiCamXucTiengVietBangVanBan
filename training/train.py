import os
import logging
from typing import Tuple, Optional, Dict, Any
import time

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup, AutoTokenizer
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
from tqdm import tqdm
import pandas as pd
import json

from model.classifier import PhoBERTSentimentClassifier
from training.config import TrainingConfig
from training.dataset import create_data_loader

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)
import pandas as pd
import numpy as np
from collections import Counter

def compute_class_weights(df):
    """Tính class weights để xử lý imbalance - ĐÃ SỬA"""
    label_counts = Counter(df['label'])
    total_samples = len(df)
    
    class_weights = {}
    for label in [0, 1, 2]:
        # SỬA LỖI: Tính toán đúng class weights
        class_weights[label] = total_samples / (len([0, 1, 2]) * label_counts[label])
    
    print(f"Class weights: {class_weights}")
    return class_weights

def clean_and_balance_data(df, max_samples_per_class=200):
    """Làm sạch và cân bằng dữ liệu - PHIÊN BẢN TỐI ƯU"""
    print("=== LÀM SẠCH DỮ LIỆU ===")
    print(f"Kích thước dataset gốc: {len(df)}")
    print(f"Phân phối gốc: {dict(df['label'].value_counts().sort_index())}")
    
    # LƯU Ý: Giữ lại TỐI ĐA dữ liệu
    original_size = len(df)
    
    # Bước 1: Làm sạch cơ bản
    df = df.dropna(subset=['text', 'label'])
    df = df[df['text'].str.strip() != '']
    
    # Bước 2: Xử lý label
    df['label'] = pd.to_numeric(df['label'], errors='coerce')
    df = df.dropna(subset=['label'])
    df['label'] = df['label'].astype(int)
    df = df[df['label'].isin([0, 1, 2])]
    
    # Bước 3: Xóa trùng lặp (chỉ nếu thực sự cần)
    # df = df.drop_duplicates(subset=['text', 'label'])  # TẠM COMMENT DÒNG NÀY
    
    print(f"Sau khi làm sạch: {len(df)} samples")
    print(f"Phân phối sau làm sạch: {dict(df['label'].value_counts().sort_index())}")
    
    # Bước 4: Cân bằng dữ liệu - GIỮ LẠI NHIỀU HƠN
    label_counts = df['label'].value_counts()
    min_count = min(max_samples_per_class, label_counts.min())
    
    # Đảm bảo có đủ dữ liệu cho mỗi class
    min_count = max(30, min_count)  # Ít nhất 30 samples mỗi class
    
    balanced_dfs = []
    for label in [0, 1, 2]:
        label_df = df[df['label'] == label]
        current_count = len(label_df)
        
        if current_count > min_count:
            # Nếu có nhiều, lấy mẫu ngẫu nhiên
            label_df = label_df.sample(min_count, random_state=42)
        # Nếu ít hơn, giữ lại tất cả
        
        balanced_dfs.append(label_df)
        print(f"Class {label}: {len(label_df)} samples")
    
    balanced_df = pd.concat(balanced_dfs).sample(frac=1, random_state=42)
    
    print(f"Dataset cuối cùng: {len(balanced_df)} samples")
    print(f"Phân phối cuối cùng: {dict(balanced_df['label'].value_counts().sort_index())}")
    
    return balanced_df

class EnhancedTrainer:
    def __init__(self, config: TrainingConfig, tokenizer=None, class_weights=None):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        if self.device.type == 'cuda':
            torch.backends.cudnn.benchmark = True

        # Khởi tạo model
        self.model = PhoBERTSentimentClassifier(
            model_name=config.model_name,
            num_classes=config.num_classes,
            dropout_rate=0.2  # Tăng dropout để tránh overfitting
        )
        self.model.to(self.device)

        # Sử dụng weighted loss nếu có class weights
        if class_weights is not None:
            weights_tensor = torch.tensor([class_weights[i] for i in range(config.num_classes)], 
                                        dtype=torch.float32).to(self.device)
            self.criterion = nn.CrossEntropyLoss(weight=weights_tensor, label_smoothing=0.1)
        else:
            self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

        # Training components
        self.optimizer = None
        self.scheduler = None

        # History
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        self.train_f1_scores = []
        self.val_f1_scores = []
        self.learning_rates = []

        self.tokenizer = tokenizer

        # Early stopping
        self.best_accuracy = -1.0
        self.best_epoch = -1
        self.patience_counter = 0
        self.patience = config.patience

    def setup_training(self, train_loader: DataLoader):
        """Thiết lập optimizer và scheduler tối ưu"""
        # Sử dụng AdamW với weight decay
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            eps=1e-8
        )

        # Scheduler với warmup
        total_steps = len(train_loader) * self.config.epochs
        warmup_steps = int(total_steps * 0.1)
        
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )

    def train_epoch(self, train_loader: DataLoader, epoch: int) -> Tuple[float, float, float]:
        """Training một epoch với gradient accumulation"""
        self.model.train()
        total_loss = 0.0
        correct_predictions = 0
        total_samples = 0
        all_predictions = []
        all_labels = []

        # Gradient accumulation
        accumulation_steps = 4
        self.optimizer.zero_grad()

        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False)

        for batch_idx, batch in enumerate(progress_bar):
            input_ids = batch['input_ids'].to(self.device, non_blocking=True)
            attention_mask = batch['attention_mask'].to(self.device, non_blocking=True)
            labels = batch['labels'].to(self.device, non_blocking=True)

            # Forward pass
            outputs = self.model(input_ids, attention_mask)
            loss = self.criterion(outputs, labels)
            
            # Gradient accumulation
            loss = loss / accumulation_steps
            loss.backward()

            if (batch_idx + 1) % accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()

            # Tính metrics
            total_loss += loss.item() * labels.size(0) * accumulation_steps
            _, predicted = torch.max(outputs, 1)
            correct_predictions += (predicted == labels).sum().item()
            total_samples += labels.size(0)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            # Update progress bar
            current_loss = total_loss / total_samples if total_samples > 0 else 0.0
            current_acc = correct_predictions / total_samples if total_samples > 0 else 0.0
            current_f1 = f1_score(all_labels, all_predictions, average='weighted') if len(all_labels) > 0 else 0.0
            
            progress_bar.set_postfix({
                'loss': f'{current_loss:.4f}',
                'acc': f'{current_acc:.4f}',
                'f1': f'{current_f1:.4f}'
            })

        # Final gradient step
        if len(train_loader) % accumulation_steps != 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad()

        # Tính metrics cuối epoch
        avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
        accuracy = correct_predictions / total_samples if total_samples > 0 else 0.0
        f1 = f1_score(all_labels, all_predictions, average='weighted') if len(all_labels) > 0 else 0.0

        self.learning_rates.append(self.scheduler.get_last_lr()[0])

        self.train_losses.append(avg_loss)
        self.train_accuracies.append(accuracy)
        self.train_f1_scores.append(f1)

        return avg_loss, accuracy, f1
        
    def evaluate(self, data_loader: DataLoader, return_preds: bool = False):
        """Evaluation với tính confidence - ĐÃ SỬA LỖI"""
        self.model.eval()
        total_loss = 0.0
        correct_predictions = 0
        total_samples = 0
        all_predictions = []
        all_labels = []
        all_probabilities = []
        all_confidences = []
        
        with torch.no_grad():
            for batch in data_loader:
                # CHẮC CHẮN có dữ liệu trong batch
                if len(batch['input_ids']) == 0:
                    continue
                    
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(input_ids, attention_mask)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item() * labels.size(0)
                probabilities = torch.softmax(outputs, dim=1)
                confidences, predicted = torch.max(probabilities, 1)
                
                correct_predictions += (predicted == labels).sum().item()
                total_samples += labels.size(0)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
                all_confidences.extend(confidences.cpu().numpy())
        
        # QUAN TRỌNG: Kiểm tra có dữ liệu không
        if total_samples == 0:
            logger.warning("⚠️ KHÔNG CÓ DỮ LIỆU TRONG VALIDATION!")
            if return_preds:
                return 0.0, 0.0, 0.0, 0.0, [], [], []
            return 0.0, 0.0, 0.0, 0.0
        
        avg_loss = total_loss / total_samples
        accuracy = correct_predictions / total_samples
        f1 = f1_score(all_labels, all_predictions, average='weighted') if len(all_predictions) > 0 else 0.0
        avg_confidence = np.mean(all_confidences) if all_confidences else 0.0
        
        if return_preds:
            return avg_loss, accuracy, f1, avg_confidence, all_predictions, all_labels, all_probabilities
        return avg_loss, accuracy, f1, avg_confidence

    def train(self, train_loader: DataLoader, val_loader: DataLoader):
        """Training với validation chi tiết"""
        logger.info("Starting enhanced training...")
        self.setup_training(train_loader)

        start_time = time.time()

        for epoch in range(self.config.epochs):
            # Training
            train_loss, train_acc, train_f1 = self.train_epoch(train_loader, epoch)

            # Validation chi tiết
            val_loss, val_acc, val_f1, val_confidence = self.evaluate(val_loader)

            logger.info(f"Epoch {epoch+1}/{self.config.epochs}:")
            logger.info(f"  Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, F1: {train_f1:.4f}")
            logger.info(f"  Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, F1: {val_f1:.4f}")
            logger.info(f"  Val Confidence: {val_confidence:.4f}")

            # Lưu model tốt nhất dựa trên accuracy
            if val_acc > self.best_accuracy:
                self.best_accuracy = val_acc
                self.best_epoch = epoch + 1
                self.patience_counter = 0
                
                # Lưu model với nhiều thông tin
                self.save_model(os.path.join(self.config.output_dir, "best_model.pt"))
                
                # Lưu tokenizer
                if self.tokenizer is not None:
                    try:
                        tokenizer_dir = os.path.join(self.config.output_dir, "tokenizer")
                        os.makedirs(tokenizer_dir, exist_ok=True)
                        self.tokenizer.save_pretrained(tokenizer_dir)
                    except Exception as e:
                        logger.warning(f"Could not save tokenizer: {e}")

                logger.info(f"  ✅ New best model saved: Accuracy {self.best_accuracy:.4f}")
            else:
                self.patience_counter += 1
                logger.info(f"  No improvement. Patience: {self.patience_counter}/{self.patience}")

            # Early stopping
            if self.patience_counter >= self.patience:
                logger.info(f"🛑 Early stopping at epoch {epoch+1}")
                break

        # Lưu model cuối cùng
        self.save_model(os.path.join(self.config.output_dir, "final_model.pt"))
        
        training_time = time.time() - start_time
        logger.info(f"Training completed in {training_time:.2f} seconds")
        logger.info(f"Best val accuracy: {self.best_accuracy:.4f} at epoch {self.best_epoch}")

    def save_model(self, path: str):
        """Lưu model với đầy đủ thông tin"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accuracies': self.train_accuracies,
            'val_accuracies': self.val_accuracies,
            'best_accuracy': self.best_accuracy,
            'best_epoch': self.best_epoch,
            'config': self.config.__dict__
        }, path)

def create_balanced_dataset(df):
    """Tạo dataset cân bằng để tránh bias"""
    label_counts = df['label'].value_counts()
    min_count = label_counts.min()
    
    balanced_dfs = []
    for label in df['label'].unique():
        label_df = df[df['label'] == label]
        if len(label_df) > min_count:
            label_df = label_df.sample(min_count, random_state=42)
        balanced_dfs.append(label_df)
    
    return pd.concat(balanced_dfs, ignore_index=True).sample(frac=1, random_state=42)

def analyze_training_data(train_df):
    """Phân tích dữ liệu training để đảm bảo chất lượng"""
    logger.info("Analyzing training data...")
    
    # Thống kê cơ bản
    label_dist = train_df['label'].value_counts().sort_index()
    logger.info(f"Label distribution: {label_dist.to_dict()}")
    
    # Kiểm tra text length
    text_lengths = train_df['text'].str.len()
    logger.info(f"Text length - Min: {text_lengths.min()}, Max: {text_lengths.max()}, Mean: {text_lengths.mean():.1f}")
    
    # Kiểm tra duplicate
    duplicates = train_df.duplicated(subset=['text']).sum()
    if duplicates > 0:
        logger.warning(f"Found {duplicates} duplicate texts")
        train_df = train_df.drop_duplicates(subset=['text'])
    
    return train_df

def train_model(train_df, val_df, config: TrainingConfig, test_df=None, tokenizer_name: Optional[str] = None):
    """Hàm training chính với cải tiến - ĐÃ SỬA LỖI VALIDATION"""
    
    logger.info("🚀 Bắt đầu training TỐI ƯU...")
    
    # KIỂM TRA DỮ LIỆU TRƯỚC KHI XỬ LÝ
    logger.info(f"Train data: {len(train_df)} samples")
    logger.info(f"Val data: {len(val_df)} samples")
    if test_df is not None:
        logger.info(f"Test data: {len(test_df)} samples")
    
    # LÀM SẠCH DỮ LIỆU - GIỮ LẠI NHIỀU DỮ LIỆU HƠN
    train_df = clean_and_balance_data(train_df, max_samples_per_class=100)
    val_df = clean_and_balance_data(val_df, max_samples_per_class=50)
    
    if test_df is not None:
        test_df = clean_and_balance_data(test_df, max_samples_per_class=50)
    
    # KIỂM TRA LẠI SAU KHI LÀM SẠCH
    logger.info(f"Sau khi làm sạch - Train: {len(train_df)}, Val: {len(val_df)}")
    
    # TÍNH CLASS WEIGHTS
    class_weights = compute_class_weights(train_df)
    
    # Load tokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            config.model_name,
            use_fast=True,
            do_lower_case=False
        )
    except:
        tokenizer = AutoTokenizer.from_pretrained("./models/tokenizer")

    # Tạo data loaders
    try:
        train_loader = create_data_loader(train_df, tokenizer, config.batch_size, config.max_length, shuffle=True)
        val_loader = create_data_loader(val_df, tokenizer, config.batch_size, config.max_length, shuffle=False)
        
        logger.info(f"Train loader: {len(train_loader)} batches")
        logger.info(f"Val loader: {len(val_loader)} batches")
        
    except Exception as e:
        logger.error(f"Lỗi tạo data loader: {e}")
        raise e

    test_loader = None
    if test_df is not None:
        test_loader = create_data_loader(test_df, tokenizer, config.batch_size, config.max_length, shuffle=False)

    # Khởi tạo trainer
    trainer = EnhancedTrainer(config, tokenizer=tokenizer, class_weights=class_weights)

    # Training
    trainer.train(train_loader, val_loader)

    # Đánh giá chi tiết - SỬA LỖI LẤY VALIDATION ACCURACY
    results = {
        "trainer": trainer,
        "best_accuracy": trainer.best_accuracy,
        "best_epoch": trainer.best_epoch,
        "final_val_accuracy": trainer.val_accuracies[-1] if trainer.val_accuracies else 0.0,
        "final_val_loss": trainer.val_losses[-1] if trainer.val_losses else 0.0
    }

    # Test evaluation
    if test_loader is not None:
        test_loss, test_acc, test_f1, test_confidence, test_preds, test_labels, test_probs = trainer.evaluate(
            test_loader, return_preds=True
        )
        
        logger.info("📊 Kết quả Test:")
        logger.info(f"  Độ chính xác: {test_acc:.4f}")
        logger.info(f"  F1 Score: {test_f1:.4f}")
        logger.info(f"  Độ tin cậy trung bình: {test_confidence:.4f}")
        
        results["test"] = {
            "accuracy": test_acc,
            "f1_score": test_f1,
            "confidence": test_confidence
        }

    logger.info("🎉 Training hoàn thành!")
    return results

# Hàm để test nhanh model sau training
def quick_test_model(model_path, test_texts):
    """Test nhanh model với các văn bản mẫu"""
    from model.classifier import SentimentAnalyzer
    
    analyzer = SentimentAnalyzer(model_path=model_path)
    
    logger.info("🧪 Quick Model Test:")
    for text in test_texts:
        result = analyzer.predict(text)
        logger.info(f"  '{text}' -> {result['sentiment']} ({result['confidence']:.3f})")
    
    return analyzer