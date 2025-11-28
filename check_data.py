import pandas as pd
from collections import Counter

def analyze_dataset(file_path):
    """Phân tích chi tiết dataset"""
    df = pd.read_csv(file_path)
    
    print("=== DATASET ANALYSIS ===")
    print(f"Total samples: {len(df)}")
    
    # Phân phối nhãn
    label_dist = Counter(df['label'])
    print(f"Label distribution: {dict(label_dist)}")
    
    # Tỷ lệ phần trăm
    for label, count in label_dist.items():
        percentage = (count / len(df)) * 100
        print(f"Label {label}: {count} samples ({percentage:.1f}%)")
    
    # Kiểm tra trùng lặp
    duplicates = df.duplicated(subset=['text']).sum()
    print(f"Duplicate texts: {duplicates}")
    
    # Hiển thị mẫu từ mỗi lớp
    print("\n=== SAMPLE TEXTS ===")
    for label in sorted(df['label'].unique()):
        samples = df[df['label'] == label]['text'].head(3).tolist()
        print(f"\nLabel {label} samples:")
        for i, text in enumerate(samples, 1):
            print(f"  {i}. {text}")
    
    # Độ dài văn bản
    text_lengths = df['text'].str.len()
    print(f"\n=== TEXT LENGTH ===")
    print(f"Min: {text_lengths.min()}, Max: {text_lengths.max()}, Mean: {text_lengths.mean():.1f}")

if __name__ == "__main__":
    analyze_dataset("sentiment_1100.csv")