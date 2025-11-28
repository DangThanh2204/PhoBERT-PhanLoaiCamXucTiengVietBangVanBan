import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer
import pandas as pd
import re
from underthesea import word_tokenize

class EnhancedSentimentDataset(Dataset):
    """Dataset cho phân loại cảm xúc với augmentation"""
    
    def __init__(self, texts, labels, tokenizer, max_length=128, augment=False):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.augment = augment
    
    def __len__(self):
        return len(self.texts)
    
    def _augment_text(self, text):
        """Augmentation đơn giản cho text"""
        # Có thể thêm các kỹ thuật augmentation khác
        words = text.split()
        if len(words) > 3 and torch.rand(1).item() > 0.7:
            # Đảo vị trí một số từ
            import random
            random.shuffle(words)
            text = ' '.join(words)
        return text
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        # Áp dụng augmentation nếu được bật
        if self.augment and torch.rand(1).item() > 0.5:
            text = self._augment_text(text)
        
        # Tokenize với cấu hình tối ưu
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt',
            return_attention_mask=True,
            return_token_type_ids=False  # PhoBERT không cần token_type_ids
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def create_data_loader(df, tokenizer, batch_size=4, max_length=128, shuffle=True, augment=False):
    """Tạo data loader từ DataFrame với augmentation"""
    dataset = EnhancedSentimentDataset(
        texts=df['text'].tolist(),
        labels=df['label'].tolist(),
        tokenizer=tokenizer,
        max_length=max_length,
        augment=augment
    )
    
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=False
    )