# download_tokenizer.py
from transformers import AutoTokenizer
import os

print("📥 Downloading tokenizer...")
try:
    tokenizer = AutoTokenizer.from_pretrained("vinai/phobert-base")
    os.makedirs("./models/tokenizer", exist_ok=True)
    tokenizer.save_pretrained("./models/tokenizer")
    print("✅ Tokenizer downloaded and saved locally!")
except Exception as e:
    print(f"❌ Error downloading tokenizer: {e}")