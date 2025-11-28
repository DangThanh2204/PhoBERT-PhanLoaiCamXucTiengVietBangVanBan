import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer, AutoConfig
import numpy as np
from typing import Dict, List, Tuple
import logging
import re
from underthesea import word_tokenize, text_normalize

logger = logging.getLogger(__name__)

class PhoBERTSentimentClassifier(nn.Module):
    """
    Mô hình phân loại cảm xúc sử dụng PhoBERT - ĐÃ CẢI THIỆN
    """
    
    def __init__(self, model_name: str = "vinai/phobert-base", 
                 num_classes: int = 3, 
                 dropout_rate: float = 0.1):  # Giảm dropout
        super(PhoBERTSentimentClassifier, self).__init__()
        
        self.model_name = model_name
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        
        # Load pre-trained PhoBERT
        self.phobert = AutoModel.from_pretrained(model_name)
        self.config = AutoConfig.from_pretrained(model_name)
        
        # Classification layers với cải tiến
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Sequential(
            nn.Linear(self.config.hidden_size, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes)
        )
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        """Khởi tạo weights cho classifier"""
        for layer in self.classifier:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.constant_(layer.bias, 0)
        
    def forward(self, input_ids: torch.Tensor, 
                attention_mask: torch.Tensor,
                token_type_ids: torch.Tensor = None) -> torch.Tensor:
        """
        Forward pass với cải tiến
        """
        
        # Get PhoBERT outputs
        outputs = self.phobert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        
        # Use [CLS] token representation for classification
        pooled_output = outputs.last_hidden_state[:, 0, :]
        
        # Apply dropout and classification
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        
        return logits

class SentimentAnalyzer:
    """
    Lớp chính để phân tích cảm xúc - ĐÃ CẢI THIỆN ĐỘ CHÍNH XÁC
    """
    
    def __init__(self, model_path: str = None, 
                 model_name: str = "vinai/phobert-base",
                 device: str = None):
        
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        
        # Tokenizer với config đặc biệt cho tiếng Việt
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=True,
            do_lower_case=False  # Giữ nguyên case cho tiếng Việt
        )
        
        # Khởi tạo model
        self.model = PhoBERTSentimentClassifier(
            model_name=model_name,
            num_classes=3
        )
        
        # Load trained weights nếu có
        if model_path:
            self.load_model(model_path)
        
        self.model.to(self.device)
        self.model.eval()
        
        # Nhãn cảm xúc với mô tả chi tiết
        self.labels = {
            0: 'TIÊU CỰC', 
            1: 'TRUNG TÍNH', 
            2: 'TÍCH CỰC'
        }
        
        self.label_descriptions = {
            'TIÊU CỰC': 'Thể hiện sự không hài lòng, phàn nàn, thất vọng',
            'TRUNG TÍNH': 'Không thể hiện rõ cảm xúc, thông tin trung lập',
            'TÍCH CỰC': 'Thể hiện sự hài lòng, khen ngợi, tích cực'
        }
        
        # Cải thiện từ khóa cảm xúc
        self.sentiment_keywords = {
            'TIÊU CỰC': ['tệ', 'xấu', 'dở', 'kém', 'thất vọng', 'không thích', 'buồn', 'chán', 
                        'đắt', 'mắc', 'khó', 'lâu', 'chậm', 'hư', 'hỏng', 'lỗi', 'khiến', 'tồi',
                        'kém chất lượng', 'đáng thất vọng', 'tệ hại', 'không hài lòng', 'rất tệ',
                        'tồi tệ', 'khó chịu', 'bực mình', 'phẫn nộ', 'ức chế', 'thô lỗ'],
            'TÍCH CỰC': ['tốt', 'hay', 'đẹp', 'xuất sắc', 'tuyệt vời', 'thích', 'hài lòng', 'vui',
                        'rẻ', 'nhanh', 'dễ', 'tiện', 'ổn', 'ok', 'good', 'nice', 'perfect', 'tuyệt',
                        'rất tốt', 'hoàn hảo', 'chất lượng', 'tuyệt vời', 'rất thích', 'hài lòng',
                        'xuất sắc', 'tuyệt hảo', 'ấn tượng', 'thú vị', 'tuyệt vời', 'nhanh chóng'],
            'TRUNG TÍNH': ['bình thường', 'trung bình', 'tạm được', 'cũng được', 'khá', 'không có gì',
                          'ổn', 'tạm ổn', 'như mong đợi', 'bình thường', 'không có gì đặc biệt',
                          'tạm chấp nhận', 'có thể', 'không ý kiến', 'trung lập']
        }
        
        # Từ phủ định
        self.negation_words = ['không', 'chẳng', 'chả', 'đâu có', 'làm gì', 'đừng', 'chưa']

        logger.info(f"Enhanced SentimentAnalyzer initialized on device: {self.device}")
    
    def load_model(self, model_path: str):
        """Load model weights từ file"""
        try:
            if model_path.endswith('.pt'):
                checkpoint = torch.load(model_path, map_location=self.device)
                if 'model_state_dict' in checkpoint:
                    self.model.load_state_dict(checkpoint['model_state_dict'])
                else:
                    self.model.load_state_dict(checkpoint)
            else:
                # Load từ directory
                self.model = torch.load(model_path, map_location=self.device)
            logger.info(f"Model loaded successfully from {model_path}")
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            # Khởi tạo model mới nếu không load được
            logger.info("Using default pre-trained model")
    
    def enhanced_preprocess_text(self, text: str) -> str:
        """
        Tiền xử lý văn bản tiếng Việt nâng cao
        """
        try:
            # Chuẩn hóa văn bản tiếng Việt
            text = str(text).strip()
            
            # Normalize text với underthesea
            text = text_normalize(text)
            
            # Xử lý các từ viết tắt phổ biến
            abbreviation_mapping = {
                'ko': 'không',
                'k': 'không', 
                'dc': 'được',
                'đc': 'được',
                'ntn': 'như thế nào',
                'tl': 'trả lời',
                'vs': 'với',
                'sg': 'sài gòn',
                'hn': 'hà nội',
                'bt': 'bình thường',
                'ok': 'tốt',
                'nice': 'tốt'
            }
            
            words = text.split()
            processed_words = []
            for word in words:
                if word.lower() in abbreviation_mapping:
                    processed_words.append(abbreviation_mapping[word.lower()])
                else:
                    processed_words.append(word)
            
            text = ' '.join(processed_words)
            
            # Tokenize tiếng Việt
            text = word_tokenize(text, format="text")
            
            # Xử lý emoticon và biểu cảm
            emoticon_patterns = {
                r':\)|:-\)|:D|:-\)|=\)': ' vui ',
                r':\(|:-\(|:\(|=\(': ' buồn ',
                r';\)|;-\)': ' hài hước ',
                r'<3': ' yêu thích ',
                r'!+': ' ! ',
                r'\?+': ' ? '
            }
            
            for pattern, replacement in emoticon_patterns.items():
                text = re.sub(pattern, replacement, text)
            
            # Loại bỏ ký tự đặc biệt nhưng giữ lại dấu câu quan trọng
            text = re.sub(r'[^\w\s\.\!\?]', ' ', text)
            
            # Chuẩn hóa khoảng trắng
            text = re.sub(r'\s+', ' ', text).strip()
            
            return text
            
        except Exception as e:
            logger.warning(f"Advanced preprocessing failed: {e}, using basic preprocessing")
            # Fallback to basic preprocessing
            text = str(text).strip().lower()
            text = re.sub(r'[^\w\s]', ' ', text)
            text = re.sub(r'\s+', ' ', text).strip()
            return text

    def detect_strong_sentiment_patterns(self, text: str) -> Dict:
        """Phát hiện các mẫu cảm xúc rõ ràng"""
        text_lower = text.lower()
        
        # Mẫu tích cực mạnh
        strong_positive = ['rất tốt', 'tuyệt vời', 'xuất sắc', 'hoàn hảo', 'rất thích', 
                          'rất hài lòng', 'chất lượng tốt', 'giao hàng nhanh', 'tuyệt hảo',
                          'ấn tượng', 'thú vị', 'nhanh chóng', 'đáng giá', 'tốt nhất']
        for pattern in strong_positive:
            if pattern in text_lower:
                return {
                    'sentiment': 'TÍCH CỰC',
                    'confidence': 0.95,
                    'method': 'pattern',
                    'pattern_matched': pattern
                }
        
        # Mẫu tiêu cực mạnh  
        strong_negative = ['rất tệ', 'tệ hại', 'thất vọng', 'không hài lòng', 'chất lượng kém',
                          'đáng thất vọng', 'không thích', 'rất tệ', 'tồi tệ', 'khó chịu',
                          'bực mình', 'phẫn nộ', 'ức chế', 'thô lỗ', 'tệ nhất']
        for pattern in strong_negative:
            if pattern in text_lower:
                return {
                    'sentiment': 'TIÊU CỰC', 
                    'confidence': 0.95,
                    'method': 'pattern',
                    'pattern_matched': pattern
                }
        
        return None

    def _model_predict(self, processed_text: str) -> Dict:
        """Dự đoán bằng model chính"""
        encoding = self.tokenizer.encode_plus(
            processed_text,
            add_special_tokens=True,
            max_length=256,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )
        
        with torch.no_grad():
            input_ids = encoding['input_ids'].to(self.device)
            attention_mask = encoding['attention_mask'].to(self.device)
            
            outputs = self.model(input_ids, attention_mask)
            probabilities = torch.softmax(outputs, dim=1).cpu().numpy()[0]
            predicted_idx = np.argmax(probabilities)
            confidence = float(probabilities[predicted_idx])
            
            return {
                'sentiment': self.labels[predicted_idx],
                'sentiment_label': predicted_idx,
                'confidence': confidence,
                'probabilities': probabilities,
                'method': 'model'
            }

    def has_negation(self, text: str, current_sentiment: str) -> bool:
        """Kiểm tra có từ phủ định không"""
        text_lower = text.lower()
        for negation in self.negation_words:
            if negation in text_lower:
                # Chỉ đảo ngược nếu từ tích cực theo sau phủ định
                words = text_lower.split()
                for i, word in enumerate(words):
                    if word in self.negation_words and i < len(words) - 1:
                        next_word = words[i + 1]
                        if (current_sentiment == 'TÍCH CỰC' and 
                            next_word in self.sentiment_keywords['TÍCH CỰC']):
                            return True
                        elif (current_sentiment == 'TIÊU CỰC' and 
                              next_word in self.sentiment_keywords['TIÊU CỰC']):
                            return True
        return False

    def invert_sentiment(self, sentiment: str) -> str:
        """Đảo ngược cảm xúc"""
        if sentiment == 'TÍCH CỰC':
            return 'TIÊU CỰC'
        elif sentiment == 'TIÊU CỰC':
            return 'TÍCH CỰC'
        return sentiment

    def rule_based_analysis(self, text: str) -> Dict:
        """Phân tích dựa trên rules khi model không chắc chắn"""
        text_lower = text.lower()
        scores = {'TIÊU CỰC': 0, 'TRUNG TÍNH': 0, 'TÍCH CỰC': 0}
        
        # Đếm từ khóa
        for sentiment, keywords in self.sentiment_keywords.items():
            for keyword in keywords:
                if keyword in text_lower:
                    scores[sentiment] += 1
        
        # Xác định cảm xúc dựa trên scores
        max_score = max(scores.values())
        if max_score == 0:
            return {
                'sentiment': 'TRUNG TÍNH',
                'confidence': 0.5,
                'method': 'rule_fallback'
            }
        
        # Tìm sentiment có score cao nhất
        for sentiment, score in scores.items():
            if score == max_score:
                confidence = min(0.8, 0.5 + (score * 0.1))
                return {
                    'sentiment': sentiment,
                    'confidence': confidence,
                    'method': 'rule_based'
                }

    def combine_predictions(self, model_result: Dict, original_text: str) -> Dict:
        """Kết hợp dự đoán model với rules"""
        text_lower = original_text.lower()
        model_sentiment = model_result['sentiment']
        model_confidence = model_result['confidence']
        
        # Nếu model confidence thấp, sử dụng rule-based
        if model_confidence < 0.6:
            rule_based = self.rule_based_analysis(original_text)
            if rule_based['confidence'] > model_confidence:
                return {
                    'text': original_text,
                    'processed_text': self.enhanced_preprocess_text(original_text),
                    'sentiment': rule_based['sentiment'],
                    'sentiment_label': list(self.labels.keys())[list(self.labels.values()).index(rule_based['sentiment'])],
                    'confidence': rule_based['confidence'],
                    'probabilities': {
                        self.labels[i]: 0.0 for i in range(len(self.labels))
                    },
                    'method': rule_based['method'],
                    'description': self.label_descriptions[rule_based['sentiment']]
                }
        
        # Kiểm tra phủ định
        if self.has_negation(text_lower, model_sentiment):
            # Đảo ngược cảm xúc nếu có phủ định
            inverted_sentiment = self.invert_sentiment(model_sentiment)
            return {
                'text': original_text,
                'processed_text': self.enhanced_preprocess_text(original_text),
                'sentiment': inverted_sentiment,
                'sentiment_label': list(self.labels.keys())[list(self.labels.values()).index(inverted_sentiment)],
                'confidence': max(0.7, model_confidence),
                'probabilities': {
                    self.labels[i]: float(prob) for i, prob in enumerate(model_result['probabilities'])
                },
                'method': 'model+negation',
                'negation_detected': True,
                'description': self.label_descriptions[inverted_sentiment]
            }
        
        return {
            'text': original_text,
            'processed_text': self.enhanced_preprocess_text(original_text),
            'sentiment': model_sentiment,
            'sentiment_label': model_result['sentiment_label'],
            'confidence': model_confidence,
            'probabilities': {
                self.labels[i]: float(prob) for i, prob in enumerate(model_result['probabilities'])
            },
            'method': 'model',
            'description': self.label_descriptions[model_sentiment]
        }

    def enhanced_predict(self, text: str) -> Dict:
        """Dự đoán cải tiến với logic rule-based backup"""
        try:
            # Kiểm tra input
            if not text or not isinstance(text, str) or len(text.strip()) == 0:
                return self.fallback_prediction(text)
                
            # Tiền xử lý
            processed_text = self.enhanced_preprocess_text(text)
            
            # Phát hiện mẫu cảm xúc mạnh
            strong_pattern = self.detect_strong_sentiment_patterns(text)
            if strong_pattern and strong_pattern['confidence'] > 0.8:
                result = strong_pattern
                result['text'] = text
                result['processed_text'] = processed_text
                result['description'] = self.label_descriptions[result['sentiment']]
                result['probabilities'] = {label: 0.0 for label in self.labels.values()}
                result['probabilities'][result['sentiment']] = result['confidence']
                return result
            
            # Dự đoán bằng model
            model_result = self._model_predict(processed_text)
            
            # Kết hợp với pattern detection
            final_result = self.combine_predictions(model_result, text)
            
            return final_result
            
        except Exception as e:
            logger.error(f"Enhanced prediction error: {e}")
            return self.fallback_prediction(text)

    def fallback_prediction(self, text: str) -> Dict:
        """Dự phòng khi có lỗi"""
        return {
            'text': text,
            'sentiment': 'TRUNG TÍNH',
            'confidence': 0.5,
            'error': 'Using fallback prediction',
            'method': 'fallback',
            'description': 'Không thể xác định cảm xúc rõ ràng'
        }

    def predict(self, text: str, return_embeddings: bool = False) -> Dict:
        """Ghi đè phương thức predict để sử dụng enhanced version"""
        return self.enhanced_predict(text)

    def predict_batch(self, texts: List[str]) -> List[Dict]:
        """
        Dự đoán cảm xúc cho nhiều văn bản với xử lý lỗi
        """
        results = []
        for text in texts:
            if not text or not isinstance(text, str) or len(text.strip()) == 0:
                results.append({
                    'text': text,
                    'sentiment': 'LỖI',
                    'confidence': 0.0,
                    'error': 'Văn bản không hợp lệ'
                })
                continue
                
            try:
                result = self.predict(text)
                results.append(result)
            except Exception as e:
                logger.error(f"Error processing text: {text}, Error: {str(e)}")
                results.append({
                    'text': text,
                    'sentiment': 'LỖI',
                    'confidence': 0.0,
                    'error': str(e)
                })
        
        return results
    
    def analyze_with_explanation(self, text: str) -> Dict:
        """
        Phân tích với giải thích chi tiết và lý do
        """
        result = self.predict(text)
        
        # Thêm giải thích chi tiết
        confidence = result['confidence']
        sentiment = result['sentiment']
        method = result.get('method', 'unknown')
        
        # Giải thích độ tin cậy
        if confidence > 0.9:
            explanation = f"Mô hình rất tự tin về kết quả {sentiment} (độ tin cậy: {confidence*100:.1f}%)"
        elif confidence > 0.7:
            explanation = f"Mô hình khá tự tin về kết quả {sentiment} (độ tin cậy: {confidence*100:.1f}%)"
        elif confidence > 0.5:
            explanation = f"Mô hình hơi nghi ngờ về kết quả {sentiment} (độ tin cậy: {confidence*100:.1f}%)"
        else:
            explanation = f"Mô hình không chắc chắn về kết quả {sentiment} (độ tin cậy: {confidence*100:.1f}%)"
        
        # Thêm thông tin về phương pháp
        if method == 'pattern':
            explanation += f". Kết quả dựa trên pattern: '{result.get('pattern_matched', '')}'"
        elif method == 'model+negation':
            explanation += ". Kết quả đã điều chỉnh do phát hiện từ phủ định"
        elif method == 'rule_based':
            explanation += ". Kết quả dựa trên phân tích từ khóa"
        
        result['explanation'] = explanation
        result['detailed_analysis'] = self._generate_detailed_analysis(result)
        
        return result
    
    def _generate_detailed_analysis(self, result: Dict) -> str:
        """
        Tạo phân tích chi tiết dựa trên kết quả
        """
        analysis = "PHÂN TÍCH CHI TIẾT:\n"
        analysis += f"📊 CẢM XÚC: {result['sentiment']}\n"
        analysis += f"🎯 ĐỘ TIN CẬY: {result['confidence']*100:.1f}%\n"
        analysis += f"📝 MÔ TẢ: {result['description']}\n"
        analysis += f"🔧 PHƯƠNG PHÁP: {result.get('method', 'unknown')}\n\n"
        
        if 'probabilities' in result:
            analysis += "XÁC SUẤT CHI TIẾT:\n"
            for label, prob in result['probabilities'].items():
                bar_length = int(prob * 20)
                bar = "█" * bar_length + "░" * (20 - bar_length)
                analysis += f"  {label}: {prob*100:5.1f}% {bar}\n"
        
        # Thêm cảnh báo nếu confidence thấp
        if result['confidence'] < 0.6:
            analysis += "\n⚠️  CẢNH BÁO: Độ tin cậy thấp, kết quả có thể không chính xác\n"
        
        return analysis

# Factory function để tạo analyzer
def create_analyzer(model_path: str = None) -> SentimentAnalyzer:
    """Factory function để tạo SentimentAnalyzer với config tối ưu"""
    return SentimentAnalyzer(model_path=model_path)