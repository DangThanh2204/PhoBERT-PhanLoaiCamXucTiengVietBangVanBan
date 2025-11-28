from flask import Flask, render_template, request, jsonify, session, send_file
from flask_cors import CORS
import os
import yaml
from flask import Response
import time
import json
import logging
from datetime import datetime
import pandas as pd
import numpy as np
from werkzeug.utils import secure_filename

from model.classifier import create_analyzer
from model.data_loader import DataLoader
from training.train import train_model, quick_test_model
from training.config import TrainingConfig

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'  # Change in production!
CORS(app)

# Load config
with open('config.yaml', 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

# Initialize analyzer
analyzer = create_analyzer()

# Custom JSON encoder để xử lý numpy types
class NumpyJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, pd.Timestamp):
            return obj.isoformat()
        return super().default(obj)

app.json_encoder = NumpyJSONEncoder

@app.route('/')
def index():
    """Trang chủ"""
    return render_template('index.html', config=config['app'])

@app.route('/analyze')
def analyze_page():
    """Trang phân tích đơn"""
    return render_template('analyze.html')

@app.route('/batch_analyze')
def batch_analyze_page():
    """Trang phân tích hàng loạt"""
    return render_template('batch_analyze.html')

def sanitize_session_data(data):
    """Làm sạch dữ liệu trước khi lưu vào session hoặc trả về JSON"""
    if isinstance(data, dict):
        return {k: sanitize_session_data(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [sanitize_session_data(item) for item in data]
    elif isinstance(data, (np.integer, np.int64, np.int32)):
        return int(data)
    elif isinstance(data, (np.floating, np.float64, np.float32)):
        return float(data)
    elif isinstance(data, np.ndarray):
        return data.tolist()
    elif isinstance(data, pd.Timestamp):
        return data.isoformat()
    else:
        return data

@app.route('/api/analyze', methods=['POST'])
def analyze_sentiment():
    """API phân tích cảm xúc - single text với cải tiến độ chính xác"""
    try:
        if not request.is_json:
            return jsonify({'success': False, 'error': 'Content-Type phải là application/json'}), 400
        
        data = request.get_json()
        if not data or 'text' not in data:
            return jsonify({'success': False, 'error': 'Thiếu trường "text" trong request body'}), 400
        
        text = data.get('text', '').strip()
        if not text:
            return jsonify({'success': False, 'error': 'Văn bản không được để trống'}), 400
        if len(text) > 1000:
            return jsonify({'success': False, 'error': 'Văn bản quá dài (tối đa 1000 ký tự)'}), 400

        # Phân tích với enhanced analyzer
        result = analyzer.analyze_with_explanation(text)
        sanitized_result = sanitize_session_data(result)

        # Lưu vào session
        if 'history' not in session:
            session['history'] = []
        session['history'].append({
            'text': text,
            'result': sanitized_result,
            'timestamp': datetime.now().isoformat(),
            'type': 'single'
        })
        if len(session['history']) > 100:
            session['history'] = session['history'][-100:]

        # Đảm bảo session được lưu
        session.modified = True

        return jsonify({'success': True, 'result': sanitized_result})

    except Exception as e:
        logger.error(f"Error in analyze_sentiment: {str(e)}")
        return jsonify({'success': False, 'error': f'Lỗi phân tích: {str(e)}'}), 500

@app.route('/api/batch_analyze', methods=['POST'])
def batch_analyze():
    """API phân tích hàng loạt - multiple texts với cải tiến"""
    try:
        if not request.is_json:
            return jsonify({'success': False, 'error': 'Content-Type phải là application/json'}), 400
        
        data = request.get_json()
        if not data or 'texts' not in data:
            return jsonify({'success': False, 'error': 'Thiếu trường "texts" trong request body'}), 400

        texts = data.get('texts', [])
        if not isinstance(texts, list) or not texts:
            return jsonify({'success': False, 'error': 'Trường "texts" phải là một mảng và không rỗng'}), 400
        if len(texts) > 1000:
            return jsonify({'success': False, 'error': 'Số lượng văn bản vượt quá giới hạn (tối đa 1000)'}), 400

        valid_texts = [t.strip() for t in texts if isinstance(t, str) and t.strip() and len(t.strip()) <= 1000]
        if not valid_texts:
            return jsonify({'success': False, 'error': 'Không có văn bản hợp lệ để phân tích'}), 400

        # Phân tích hàng loạt với enhanced analyzer
        results = analyzer.predict_batch(valid_texts)
        sanitized_results = [sanitize_session_data(r) for r in results]

        # LƯU TẤT CẢ PHÂN TÍCH HÀNG LOẠT VÀO HISTORY
        if 'history' not in session:
            session['history'] = []
        
        for text, result in zip(valid_texts, sanitized_results):
            session['history'].append({
                'text': text,
                'result': result,
                'timestamp': datetime.now().isoformat(),
                'type': 'batch'
            })
        
        # Giới hạn lịch sử
        if len(session['history']) > 100:
            session['history'] = session['history'][-100:]

        session.modified = True

        # Thống kê chi tiết
        sentiment_counts = {}
        confidence_sum = 0
        valid_results = 0
        
        for r in sanitized_results:
            sentiment = r.get('sentiment', 'LỖI')
            confidence = r.get('confidence', 0)
            sentiment_counts[sentiment] = sentiment_counts.get(sentiment, 0) + 1
            if confidence > 0:
                confidence_sum += confidence
                valid_results += 1

        avg_confidence = confidence_sum / valid_results if valid_results > 0 else 0

        return jsonify({
            'success': True,
            'results': sanitized_results,
            'statistics': {
                'total': len(sanitized_results),
                'sentiment_distribution': sentiment_counts,
                'processed': len(valid_texts),
                'invalid': len(texts) - len(valid_texts),
                'average_confidence': round(avg_confidence, 3)
            }
        })

    except Exception as e:
        logger.error(f"Error in batch_analyze: {str(e)}")
        return jsonify({'success': False, 'error': f'Lỗi phân tích hàng loạt: {str(e)}'}), 500

@app.route('/api/upload_file', methods=['POST'])
def upload_file():
    """API upload file để phân tích với cải tiến"""
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'Không tìm thấy file trong request'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'Không có file được chọn'}), 400

        allowed_extensions = {'.csv', '.txt', '.xlsx'}
        file_ext = os.path.splitext(file.filename)[1].lower()
        if file_ext not in allowed_extensions:
            return jsonify({'success': False, 'error': f'Chỉ chấp nhận: {", ".join(allowed_extensions)}'}), 400

        file.seek(0, os.SEEK_END)
        if file.tell() > 10 * 1024 * 1024:
            return jsonify({'success': False, 'error': 'Kích thước file quá lớn (tối đa 10MB)'}), 400
        file.seek(0)

        texts = []
        if file_ext == '.csv':
            df = pd.read_csv(file)
            if 'text' not in df.columns:
                return jsonify({'success': False, 'error': 'File CSV phải có cột "text"'}), 400
            texts = df['text'].dropna().astype(str).tolist()
        elif file_ext == '.txt':
            texts = [line.strip() for line in file.read().decode('utf-8').split('\n') if line.strip()]
        elif file_ext == '.xlsx':
            df = pd.read_excel(file)
            if 'text' not in df.columns:
                return jsonify({'success': False, 'error': 'File Excel phải có cột "text"'}), 400
            texts = df['text'].dropna().astype(str).tolist()

        if not texts:
            return jsonify({'success': False, 'error': 'File không chứa dữ liệu hợp lệ'}), 400
        if len(texts) > 10000:
            return jsonify({'success': False, 'error': 'Số lượng văn bản vượt quá giới hạn (tối đa 10,000)'}), 400

        valid_texts = [t for t in texts if t and len(t) <= 1000]
        if not valid_texts:
            return jsonify({'success': False, 'error': 'Không có văn bản hợp lệ trong file'}), 400

        # Phân tích với enhanced analyzer
        results = analyzer.predict_batch(valid_texts)
        sanitized_results = [sanitize_session_data(r) for r in results]

        # LƯU TẤT CẢ PHÂN TÍCH TỪ FILE VÀO HISTORY
        if 'history' not in session:
            session['history'] = []
        
        for text, result in zip(valid_texts, sanitized_results):
            session['history'].append({
                'text': text,
                'result': result,
                'timestamp': datetime.now().isoformat(),
                'type': 'file_upload'
            })
        
        # Giới hạn lịch sử
        if len(session['history']) > 100:
            session['history'] = session['history'][-100:]

        session.modified = True

        # Tạo file kết quả chi tiết
        output_data = []
        for r in sanitized_results:
            output_data.append({
                'text': r['text'],
                'sentiment': r.get('sentiment', 'LỖI'),
                'confidence': float(r.get('confidence', 0)),
                'processed_text': r.get('processed_text', ''),
                'method': r.get('method', 'unknown'),
                'description': r.get('description', '')
            })
        
        output_df = pd.DataFrame(output_data)

        output_filename = f"sentiment_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        output_path = os.path.join('temp', output_filename)
        os.makedirs('temp', exist_ok=True)
        output_df.to_csv(output_path, index=False, encoding='utf-8')

        # Thống kê chi tiết
        sentiment_dist = {}
        method_dist = {}
        confidence_sum = 0
        valid_results = 0
        
        for r in sanitized_results:
            sentiment = r.get('sentiment', 'LỖI')
            method = r.get('method', 'unknown')
            confidence = r.get('confidence', 0)
            
            sentiment_dist[sentiment] = sentiment_dist.get(sentiment, 0) + 1
            method_dist[method] = method_dist.get(method, 0) + 1
            
            if confidence > 0:
                confidence_sum += confidence
                valid_results += 1

        avg_confidence = confidence_sum / valid_results if valid_results > 0 else 0

        return jsonify({
            'success': True,
            'results': sanitized_results,
            'download_url': f'/api/download/{output_filename}',
            'statistics': {
                'total': len(texts),
                'processed': len(valid_texts),
                'invalid': len(texts) - len(valid_texts),
                'sentiment_distribution': sentiment_dist,
                'method_distribution': method_dist,
                'average_confidence': round(avg_confidence, 3)
            }
        })

    except Exception as e:
        logger.error(f"Error in upload_file: {str(e)}")
        return jsonify({'success': False, 'error': f'Lỗi xử lý file: {str(e)}'}), 500

@app.route('/api/history', methods=['GET'])
def get_history():
    """Lấy lịch sử phân tích với thông tin chi tiết"""
    try:
        history = session.get('history', [])
        sanitized_history = sanitize_session_data(history)
        
        # Thêm thống kê cho history
        total_analyses = len(history)
        sentiment_stats = {}
        confidence_sum = 0
        valid_analyses = 0
        
        for item in history:
            sentiment = item['result'].get('sentiment', 'LỖI')
            confidence = item['result'].get('confidence', 0)
            sentiment_stats[sentiment] = sentiment_stats.get(sentiment, 0) + 1
            if confidence > 0:
                confidence_sum += confidence
                valid_analyses += 1
        
        avg_confidence = confidence_sum / valid_analyses if valid_analyses > 0 else 0
        
        return jsonify({
            'success': True, 
            'history': sanitized_history,
            'stats': {
                'total_analyses': total_analyses,
                'sentiment_distribution': sentiment_stats,
                'average_confidence': round(avg_confidence, 3)
            }
        })
    except Exception as e:
        logger.error(f"Error getting history: {str(e)}")
        return jsonify({'success': False, 'error': 'Lỗi khi lấy lịch sử'}), 500
        
@app.route('/api/download/<filename>')
def download_file(filename):
    """Download file kết quả"""
    try:
        safe_filename = secure_filename(filename)
        file_path = os.path.join('temp', safe_filename)
        if not os.path.exists(file_path):
            return jsonify({'error': 'File không tồn tại'}), 404
        return send_file(file_path, as_attachment=True, download_name=safe_filename)
    except Exception as e:
        logger.error(f"Error downloading file: {str(e)}")
        return jsonify({'error': 'Lỗi khi tải file'}), 500

@app.route('/api/clear_history', methods=['POST'])
def clear_history():
    """Xóa lịch sử phân tích"""
    try:
        session.pop('history', None)
        session.modified = True
        return jsonify({'success': True, 'message': 'Đã xóa lịch sử phân tích'})
    except Exception as e:
        logger.error(f"Error clearing history: {str(e)}")
        return jsonify({'success': False, 'error': 'Lỗi khi xóa lịch sử'}), 500

@app.route('/api/model_info', methods=['GET'])
def get_model_info():
    """Lấy thông tin model với chi tiết enhanced"""
    try:
        model_info = {
            'success': True,
            'model': {
                'name': getattr(analyzer, 'model_name', 'Unknown'),
                'device': str(getattr(analyzer, 'device', 'Unknown')),
                'labels': getattr(analyzer, 'labels', []),
                'version': getattr(analyzer, 'version', '2.0.0'),  # Updated version
                'description': 'Enhanced Sentiment Analysis Model với pattern matching và rule-based fallback',
                'features': [
                    'Pattern matching cho cảm xúc mạnh',
                    'Xử lý phủ định thông minh',
                    'Rule-based fallback',
                    'Tiền xử lý tiếng Việt nâng cao'
                ]
            }
        }
        return jsonify(model_info)
    except Exception as e:
        logger.error(f"Error getting model info: {str(e)}")
        return jsonify({'success': False, 'error': 'Lỗi khi lấy thông tin model'}), 500
        
@app.route('/api/stats/stream')
def stats_stream():
    """Stream thống kê real-time"""
    def generate_stats():
        """Generate real-time stats updates"""
        previous_history_count = len(session.get('history', []))
        
        while True:
            try:
                current_history = session.get('history', [])
                current_count = len(current_history)
                
                # Chỉ gửi update khi có thay đổi
                if current_count != previous_history_count:
                    stats = calculate_real_time_stats(current_history)
                    yield f"data: {json.dumps(stats, cls=NumpyJSONEncoder)}\n\n"
                    previous_history_count = current_count
                    # Force flush
                    yield ''
                
                time.sleep(2)  # Kiểm tra mỗi 2 giây
            except Exception as e:
                logger.error(f"Stats stream error: {str(e)}")
                yield f"data: {json.dumps({'error': 'Stream disconnected'})}\n\n"
                break
    
    return Response(generate_stats(), mimetype='text/event-stream')

def calculate_real_time_stats(history):
    """Calculate real-time statistics from history với enhanced metrics"""
    if not history:
        return {
            'total': 0,
            'sentiment_counts': {'TÍCH CỰC': 0, 'TRUNG TÍNH': 0, 'TIÊU CỰC': 0, 'LỖI': 0},
            'avg_confidence': 0,
            'method_distribution': {},
            'last_update': datetime.now().isoformat(),
            'recent_analyses': []
        }
    
    sentiment_counts = {'TÍCH CỰC': 0, 'TRUNG TÍNH': 0, 'TIÊU CỰC': 0, 'LỖI': 0}
    method_distribution = {}
    total_confidence = 0
    valid_analyses = 0
    
    for item in history:
        result = item['result']
        sentiment = result.get('sentiment', 'LỖI')
        confidence = result.get('confidence', 0)
        method = result.get('method', 'unknown')
        
        if sentiment in sentiment_counts:
            sentiment_counts[sentiment] += 1
        else:
            sentiment_counts['LỖI'] += 1
            
        method_distribution[method] = method_distribution.get(method, 0) + 1
        
        if confidence > 0:
            total_confidence += confidence
            valid_analyses += 1
    
    return {
        'total': len(history),
        'sentiment_counts': sentiment_counts,
        'method_distribution': method_distribution,
        'avg_confidence': total_confidence / valid_analyses if valid_analyses > 0 else 0,
        'last_update': datetime.now().isoformat(),
        'recent_analyses': history[-5:]  # 5 phân tích gần nhất
    }

@app.route('/api/stats/current')
def get_current_stats():
    """Lấy thống kê hiện tại với enhanced metrics"""
    try:
        history = session.get('history', [])
        stats = calculate_real_time_stats(history)
        return jsonify({'success': True, 'stats': stats})
    except Exception as e:
        logger.error(f"Error getting current stats: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/train', methods=['POST'])
def train_model_api():
    """API training model với enhanced features - ĐÃ SỬA LỖI DỮ LIỆU UNDEFINED"""
    try:
        # KIỂM TRA NẾU CÓ UPLOAD FILE
        if 'file' in request.files:
            file = request.files['file']
            if file.filename != '':
                return train_from_file(file, request)
        
        # NẾU KHÔNG CÓ FILE, DÙNG DỮ LIỆU MẪU
        if not request.is_json:
            return jsonify({'success': False, 'error': 'Content-Type phải là application/json hoặc upload file'}), 400
        
        data = request.get_json() or {}
        
        # SỬA LỖI: Import DataLoader đúng cách
        from model.data_loader import DataLoader
        
        train_config = TrainingConfig(
            epochs=data.get('epochs', 5),
            learning_rate=data.get('learning_rate', 2e-5),
            batch_size=data.get('batch_size', 8),
            max_length=data.get('max_length', 128),
            output_dir="./models/saved_models"
        )
        
        data_loader = DataLoader()
        
        # Sử dụng sample data chất lượng cao
        sample_df = data_loader.load_sample_data()
        train_df, val_df, test_df = data_loader.split_data(
            test_size=0.2, 
            val_size=0.1
        )

        # Training với dữ liệu mẫu
        results = train_model(train_df, val_df, train_config, test_df=test_df)
        
        # Test nhanh model mới training
        test_texts = [
            "Sản phẩm tuyệt vời, chất lượng tốt!",
            "Dịch vụ rất tệ, không hài lòng.",
            "Sản phẩm bình thường, không có gì đặc biệt."
        ]
        
        quick_test_results = []
        try:
            # SỬA LỖI: Import create_analyzer đúng cách
            from model.classifier import create_analyzer
            test_analyzer = create_analyzer("./models/saved_models/best_model.pt")
            for text in test_texts:
                result = test_analyzer.predict(text)
                quick_test_results.append({
                    'text': text,
                    'sentiment': result.get('sentiment', 'LỖI'),
                    'confidence': result.get('confidence', 0),
                    'method': result.get('method', 'unknown')
                })
        except Exception as e:
            logger.warning(f"Quick test failed: {e}")
            quick_test_results = [{'error': str(e)}]

        # ĐẢM BẢO TẤT CẢ DỮ LIỆU ĐỀU TỒN TẠI
        trainer = results.get('trainer', {})
        training_stats = {
            'best_accuracy': results.get('best_accuracy', 0),
            'best_epoch': results.get('best_epoch', 0),
            'test_accuracy': results.get('test', {}).get('accuracy', 0),
            'test_f1_score': results.get('test', {}).get('f1_score', 0),
            'final_train_accuracy': trainer.train_accuracies[-1] if trainer and hasattr(trainer, 'train_accuracies') and trainer.train_accuracies else 0,
            'final_val_accuracy': trainer.val_accuracies[-1] if trainer and hasattr(trainer, 'val_accuracies') and trainer.val_accuracies else 0,
            'final_train_loss': trainer.train_losses[-1] if trainer and hasattr(trainer, 'train_losses') and trainer.train_losses else 0,
            'final_val_loss': trainer.val_losses[-1] if trainer and hasattr(trainer, 'val_losses') and trainer.val_losses else 0,
            'epochs': len(trainer.train_losses) if trainer and hasattr(trainer, 'train_losses') else 0
        }

        return jsonify({
            'success': True,
            'message': 'Training completed successfully với enhanced features',
            'training_stats': training_stats,
            'quick_test': quick_test_results
        })

    except Exception as e:
        logger.error(f"Error in training: {str(e)}")
        return jsonify({'success': False, 'error': f'Lỗi training: {str(e)}'}), 500

def train_from_file(file, request):
    """Training từ file upload - ĐÃ SỬA LỖI DỮ LIỆU UNDEFINED"""
    try:
        # KIỂM TRA FILE
        if file.filename == '':
            return jsonify({'success': False, 'error': 'Không có file được chọn'}), 400

        allowed_extensions = {'.csv'}
        file_ext = os.path.splitext(file.filename)[1].lower()
        if file_ext not in allowed_extensions:
            return jsonify({'success': False, 'error': f'Chỉ chấp nhận file CSV'}), 400

        # KIỂM TRA KÍCH THƯỚC
        file.seek(0, os.SEEK_END)
        if file.tell() > 10 * 1024 * 1024:  # 10MB
            return jsonify({'success': False, 'error': 'Kích thước file quá lớn (tối đa 10MB)'}), 400
        file.seek(0)

        # ĐỌC FILE CSV
        df = pd.read_csv(file)
        
        # KIỂM TRA CỘT BẮT BUỘC
        if 'text' not in df.columns or 'label' not in df.columns:
            return jsonify({'success': False, 'error': 'File CSV phải có cột "text" và "label"'}), 400
        
        # LỌC DỮ LIỆU HỢP LỆ - GIỮ LẠI ĐỦ DỮ LIỆU
        df = df.dropna(subset=['text', 'label'])
        df = df[df['text'].astype(str).str.strip() != '']
        df['label'] = pd.to_numeric(df['label'], errors='coerce')
        df = df.dropna(subset=['label'])
        df['label'] = df['label'].astype(int)
        
        # KIỂM TRA LABEL HỢP LỆ (0, 1, 2)
        valid_labels = [0, 1, 2]
        df = df[df['label'].isin(valid_labels)]
        
        print(f"✅ Valid data after filtering: {len(df)} samples")
        
        if len(df) < 30:  # Tối thiểu 30 samples
            return jsonify({'success': False, 'error': f'Không đủ dữ liệu hợp lệ. Cần ít nhất 30 samples, chỉ có {len(df)}'}), 400

        # ⚡ GIỚI HẠN SỐ LƯỢNG SAMPLES ĐỂ TRAINING NHANH
        if len(df) > 500:
            df = df.sample(500, random_state=42)
            print(f"Sampled 500 records for faster training")

        # LẤY THAM SỐ TRAINING TỪ FORM DATA
        epochs = int(request.form.get('epochs', 5))
        learning_rate = float(request.form.get('learning_rate', 2e-5))
        batch_size = int(request.form.get('batch_size', 8))
        max_length = int(request.form.get('max_length', 128))

        # CHIA DỮ LIỆU
        from sklearn.model_selection import train_test_split
        
        # ⚡ TỐI ƯU: Giới hạn số lượng samples nếu quá nhiều
        if len(df) > 1000:
            df = df.sample(1000, random_state=42)
            logger.info(f"Sampled 1000 records for faster training")

        train_df, temp_df = train_test_split(df, test_size=0.3, random_state=42, stratify=df['label'])
        val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42, stratify=temp_df['label'])

        # CONFIG TRAINING với enhanced settings
        train_config = TrainingConfig(
            epochs=epochs,
            learning_rate=learning_rate,
            batch_size=batch_size,
            max_length=max_length,
            output_dir="./models/saved_models/upload_trained"
        )

        # Training với enhanced trainer
        results = train_model(train_df, val_df, train_config, test_df=test_df)

        # THỐNG KÊ CHI TIẾT
        stats = {
            'total_samples': len(df),
            'train_samples': len(train_df),
            'val_samples': len(val_df),
            'test_samples': len(test_df),
            'label_distribution': df['label'].value_counts().to_dict()
        }

        # LẤY TEST RESULTS NẾU CÓ
        test_accuracy = 0.0
        test_f1 = 0.0
        if "test" in results:
            test_accuracy = results["test"].get("accuracy", 0)
            test_f1 = results["test"].get("f1_score", 0)

        # Test nhanh model mới training
        quick_test_results = []
        try:
            from model.classifier import create_analyzer
            test_analyzer = create_analyzer("./models/saved_models/upload_trained/best_model.pt")
            test_texts = [
                "Sản phẩm tuyệt vời, chất lượng tốt!",
                "Dịch vụ rất tệ, không hài lòng.",
                "Sản phẩm bình thường, không có gì đặc biệt."
            ]
            for text in test_texts:
                result = test_analyzer.predict(text)
                quick_test_results.append({
                    'text': text,
                    'sentiment': result.get('sentiment', 'LỖI'),
                    'confidence': result.get('confidence', 0),
                    'method': result.get('method', 'unknown')
                })
        except Exception as e:
            logger.warning(f"Quick test failed: {e}")
            quick_test_results = [{'error': str(e)}]

        # ĐẢM BẢO TẤT CẢ DỮ LIỆU ĐỀU TỒN TẠI
        trainer = results.get('trainer', {})
        training_stats = {
            'best_accuracy': results.get('best_accuracy', 0),
            'best_epoch': results.get('best_epoch', 0),
            'test_accuracy': results.get('test', {}).get('accuracy', 0),
            'test_f1_score': results.get('test', {}).get('f1_score', 0),
            'final_train_accuracy': trainer.train_accuracies[-1] if trainer and hasattr(trainer, 'train_accuracies') and trainer.train_accuracies else 0,
            'final_val_accuracy': results.get('final_val_accuracy', 0),  # SỬA Ở ĐÂY
            'final_train_loss': trainer.train_losses[-1] if trainer and hasattr(trainer, 'train_losses') and trainer.train_losses else 0,
            'final_val_loss': results.get('final_val_loss', 0),  # SỬA Ở ĐÂY
            'epochs': len(trainer.train_losses) if trainer and hasattr(trainer, 'train_losses') else 0
        }

        return jsonify({
            'success': True,
            'message': 'Training từ file hoàn thành!',
            'training_stats': training_stats,
            'data_stats': stats,
            'quick_test': quick_test_results
        })

    except Exception as e:
        logger.error(f"Error in train_from_file: {str(e)}")
        return jsonify({'success': False, 'error': f'Lỗi training từ file: {str(e)}'}), 500
 
@app.route('/train')
def train_page():
    """Trang upload file để training"""
    return render_template('train.html')
    
@app.route('/stats')
def stats_page():
    """Trang thống kê chi tiết"""
    return render_template('stats.html')

@app.route('/api/test_samples', methods=['GET'])
def test_samples():
    """API test với các mẫu có sẵn để kiểm tra độ chính xác"""
    test_cases = [
        {"text": "Sản phẩm tuyệt vời, chất lượng tốt!", "expected": "TÍCH CỰC"},
        {"text": "Dịch vụ rất tệ, không hài lòng.", "expected": "TIÊU CỰC"},
        {"text": "Sản phẩm bình thường, không có gì đặc biệt.", "expected": "TRUNG TÍNH"},
        {"text": "Tuyệt vời! Sẽ mua lại lần sau.", "expected": "TÍCH CỰC"},
        {"text": "Chất lượng kém, không đúng như mô tả.", "expected": "TIÊU CỰC"},
        {"text": "Giao hàng nhanh, đóng gói cẩn thận.", "expected": "TÍCH CỰC"},
        {"text": "Nhân viên tư vấn nhiệt tình, chuyên nghiệp.", "expected": "TÍCH CỰC"},
        {"text": "Sản phẩm lỗi, cần cải thiện chất lượng.", "expected": "TIÊU CỰC"},
        {"text": "Đúng như mong đợi, giá cả hợp lý.", "expected": "TÍCH CỰC"},
        {"text": "Rất thất vọng về dịch vụ này.", "expected": "TIÊU CỰC"}
    ]
    
    results = []
    correct_predictions = 0
    
    for test_case in test_cases:
        try:
            result = analyzer.predict(test_case["text"])
            is_correct = result['sentiment'] == test_case["expected"]
            if is_correct:
                correct_predictions += 1
                
            results.append({
                'text': test_case["text"],
                'expected': test_case["expected"],
                'actual': result['sentiment'],
                'confidence': result['confidence'],
                'correct': is_correct,
                'method': result.get('method', 'unknown')
            })
        except Exception as e:
            results.append({
                'text': test_case["text"],
                'expected': test_case["expected"],
                'actual': 'LỖI',
                'confidence': 0,
                'correct': False,
                'error': str(e)
            })
    
    accuracy = correct_predictions / len(test_cases) if test_cases else 0
    
    return jsonify({
        'success': True,
        'accuracy': accuracy,
        'correct_predictions': correct_predictions,
        'total_tests': len(test_cases),
        'results': results
    })

@app.errorhandler(404)
def not_found(error):
    return jsonify({'success': False, 'error': 'Endpoint not found'}), 404

@app.errorhandler(405)
def method_not_allowed(error):
    return jsonify({'success': False, 'error': 'Method not allowed'}), 405

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'success': False, 'error': 'Internal server error'}), 500

if __name__ == '__main__':
    os.makedirs('temp', exist_ok=True)
    os.makedirs('models/saved_models', exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    
    app.run(
        host=config['app']['host'],
        port=config['app']['port'],
        debug=config['app']['debug']
    )