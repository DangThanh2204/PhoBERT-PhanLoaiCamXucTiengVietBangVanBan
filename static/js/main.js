// Main JavaScript utilities for Vietnamese Sentiment Analysis

class SentimentApp {
    constructor() {
        this.init();
    }

    init() {
        this.setupEventListeners();
        this.loadModelInfo();
        console.log('Vietnamese Sentiment Analysis App initialized');
    }

    setupEventListeners() {
        // Global event listeners can be added here
        document.addEventListener('DOMContentLoaded', () => {
            this.handlePageSpecificFeatures();
        });
    }

    handlePageSpecificFeatures() {
        const currentPage = window.location.pathname;
        
        if (currentPage.includes('analyze')) {
            this.setupSingleAnalysis();
        } else if (currentPage.includes('batch_analyze')) {
            this.setupBatchAnalysis();
        } else {
            this.setupHomePage();
        }
    }

    setupHomePage() {
        // Home page specific initialization
        this.updateHistoryDisplay();
    }

    setupSingleAnalysis() {
        // Single analysis page initialization
        console.log('Single analysis page setup');
    }

    setupBatchAnalysis() {
        // Batch analysis page initialization
        console.log('Batch analysis page setup');
    }

    async loadModelInfo() {
        try {
            const response = await fetch('/api/model_info');
            const data = await response.json();
            
            if (data.success) {
                this.modelInfo = data.model;
                this.updateModelInfoDisplay();
            }
        } catch (error) {
            console.error('Failed to load model info:', error);
        }
    }

    updateModelInfoDisplay() {
        // Update UI with model information if needed
        const modelInfoElement = document.getElementById('modelInfo');
        if (modelInfoElement && this.modelInfo) {
            modelInfoElement.innerHTML = `
                <small class="text-muted">
                    Model: ${this.modelInfo.name} | Device: ${this.modelInfo.device}
                </small>
            `;
        }
    }

    async updateHistoryDisplay() {
        try {
            const response = await fetch('/api/history');
            const data = await response.json();
            
            if (data.success && data.history.length > 0) {
                this.displayHistory(data.history);
            }
        } catch (error) {
            console.error('Failed to load history:', error);
        }
    }

    displayHistory(history) {
        const historyElement = document.getElementById('historySection');
        if (!historyElement) return;

        let historyHTML = `
            <div class="card">
                <div class="card-header bg-secondary text-white">
                    <h6 class="mb-0">
                        <i class="fas fa-history me-2"></i>
                        Lịch sử Phân tích Gần đây
                    </h6>
                </div>
                <div class="card-body">
                    <div class="list-group">
        `;

        history.slice(-5).forEach((item, index) => {
            const sentimentClass = this.getSentimentClass(item.result.sentiment);
            historyHTML += `
                <div class="list-group-item">
                    <div class="d-flex justify-content-between align-items-start">
                        <div class="flex-grow-1">
                            <p class="mb-1">${this.truncateText(item.text, 80)}</p>
                            <span class="badge ${sentimentClass.badge}">
                                ${item.result.sentiment} (${(item.result.confidence * 100).toFixed(1)}%)
                            </span>
                        </div>
                        <small class="text-muted ms-2">${this.formatTime(item.timestamp)}</small>
                    </div>
                </div>
            `;
        });

        historyHTML += `
                    </div>
                    <div class="text-center mt-3">
                        <button class="btn btn-sm btn-outline-secondary" onclick="clearHistory()">
                            <i class="fas fa-trash me-1"></i>Xóa lịch sử
                        </button>
                    </div>
                </div>
            </div>
        `;

        historyElement.innerHTML = historyHTML;
    }

    getSentimentClass(sentiment) {
        switch(sentiment) {
            case 'TÍCH CỰC':
                return { badge: 'bg-success' };
            case 'TIÊU CỰC':
                return { badge: 'bg-danger' };
            case 'TRUNG TÍNH':
                return { badge: 'bg-warning' };
            default:
                return { badge: 'bg-secondary' };
        }
    }

    truncateText(text, maxLength) {
        if (text.length <= maxLength) return text;
        return text.substring(0, maxLength) + '...';
    }

    formatTime(timestamp) {
        const date = new Date(timestamp);
        return date.toLocaleTimeString('vi-VN', {
            hour: '2-digit',
            minute: '2-digit'
        });
    }
}

// Global utility functions
function showNotification(message, type = 'info') {
    const alertClass = {
        'success': 'alert-success',
        'error': 'alert-danger',
        'warning': 'alert-warning',
        'info': 'alert-info'
    }[type] || 'alert-info';

    const notification = document.createElement('div');
    notification.className = `alert ${alertClass} alert-dismissible fade show`;
    notification.innerHTML = `
        ${message}
        <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
    `;

    // Add to page
    const container = document.querySelector('.container') || document.body;
    container.insertBefore(notification, container.firstChild);

    // Auto remove after 5 seconds
    setTimeout(() => {
        if (notification.parentNode) {
            notification.remove();
        }
    }, 5000);
}

function formatPercentage(value) {
    return (value * 100).toFixed(2) + '%';
}

function debounce(func, wait) {
    let timeout;
    return function executedFunction(...args) {
        const later = () => {
            clearTimeout(timeout);
            func(...args);
        };
        clearTimeout(timeout);
        timeout = setTimeout(later, wait);
    };
}

// Global history functions
async function clearHistory() {
    try {
        const response = await fetch('/api/clear_history', {
            method: 'POST'
        });
        const data = await response.json();
        
        if (data.success) {
            showNotification('Đã xóa lịch sử phân tích', 'success');
            setTimeout(() => {
                window.location.reload();
            }, 1000);
        }
    } catch (error) {
        showNotification('Lỗi khi xóa lịch sử: ' + error.message, 'error');
    }
}

// Initialize app when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    window.sentimentApp = new SentimentApp();
});

// Export for use in other modules
if (typeof module !== 'undefined' && module.exports) {
    module.exports = { SentimentApp, showNotification, formatPercentage, debounce };
}