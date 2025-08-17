// Main JavaScript for AI Traffic Analysis System

document.addEventListener('DOMContentLoaded', function() {
    // Initialize tooltips if Bootstrap is available
    if (typeof bootstrap !== 'undefined') {
        const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
        const tooltipList = tooltipTriggerList.map(function(tooltipTriggerEl) {
            return new bootstrap.Tooltip(tooltipTriggerEl);
        });
    }
    
    // Auto-hide alerts after 5 seconds
    const alerts = document.querySelectorAll('.alert:not(.alert-permanent)');
    alerts.forEach(function(alert) {
        setTimeout(function() {
            const bsAlert = new bootstrap.Alert(alert);
            bsAlert.close();
        }, 5000);
    });
    
    // Smooth scrolling for anchor links
    const anchorLinks = document.querySelectorAll('a[href^="#"]');
    anchorLinks.forEach(function(link) {
        link.addEventListener('click', function(e) {
            e.preventDefault();
            const target = document.querySelector(this.getAttribute('href'));
            if (target) {
                target.scrollIntoView({
                    behavior: 'smooth',
                    block: 'start'
                });
            }
        });
    });
    
    // Add loading animation to buttons on form submission
    const forms = document.querySelectorAll('form');
    forms.forEach(function(form) {
        form.addEventListener('submit', function() {
            const submitBtn = form.querySelector('button[type="submit"]');
            if (submitBtn && !submitBtn.disabled) {
                const originalText = submitBtn.innerHTML;
                submitBtn.innerHTML = '<i class="fas fa-spinner fa-spin me-2"></i>Processing...';
                submitBtn.disabled = true;
                
                // Re-enable after 30 seconds as fallback
                setTimeout(function() {
                    submitBtn.innerHTML = originalText;
                    submitBtn.disabled = false;
                }, 30000);
            }
        });
    });
});

// Utility functions
const TrafficAnalysis = {
    // Format file size
    formatFileSize: function(bytes) {
        if (bytes === 0) return '0 Bytes';
        const k = 1024;
        const sizes = ['Bytes', 'KB', 'MB', 'GB', 'TB'];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
    },
    
    // Format duration
    formatDuration: function(seconds) {
        const hours = Math.floor(seconds / 3600);
        const minutes = Math.floor((seconds % 3600) / 60);
        const secs = Math.floor(seconds % 60);
        
        if (hours > 0) {
            return `${hours}h ${minutes}m ${secs}s`;
        } else if (minutes > 0) {
            return `${minutes}m ${secs}s`;
        } else {
            return `${secs}s`;
        }
    },
    
    // Show loading spinner
    showLoading: function(element, message = 'Loading...') {
        if (element) {
            element.innerHTML = `
                <div class="text-center py-4">
                    <div class="spinner-border text-primary" role="status">
                        <span class="visually-hidden">Loading...</span>
                    </div>
                    <p class="mt-2 text-muted">${message}</p>
                </div>
            `;
        }
    },
    
    // Show error message
    showError: function(element, message = 'An error occurred') {
        if (element) {
            element.innerHTML = `
                <div class="alert alert-danger text-center">
                    <i class="fas fa-exclamation-triangle me-2"></i>
                    ${message}
                </div>
            `;
        }
    },
    
    // Validate video file
    validateVideoFile: function(file) {
        const validTypes = ['video/mp4', 'video/avi', 'video/mov', 'video/mkv', 'video/wmv', 'video/flv', 'video/webm'];
        const maxSize = 500 * 1024 * 1024; // 500MB
        
        if (!file) {
            return { valid: false, error: 'No file selected' };
        }
        
        if (!validTypes.includes(file.type)) {
            return { valid: false, error: 'Invalid file type. Please upload a video file.' };
        }
        
        if (file.size > maxSize) {
            return { valid: false, error: 'File size must be less than 500MB.' };
        }
        
        return { valid: true };
    },
    
    // Show notification
    showNotification: function(message, type = 'info') {
        const alertClass = {
            'success': 'alert-success',
            'error': 'alert-danger',
            'warning': 'alert-warning',
            'info': 'alert-info'
        }[type] || 'alert-info';
        
        const icon = {
            'success': 'fas fa-check-circle',
            'error': 'fas fa-exclamation-triangle',
            'warning': 'fas fa-exclamation-circle',
            'info': 'fas fa-info-circle'
        }[type] || 'fas fa-info-circle';
        
        const alertHtml = `
            <div class="alert ${alertClass} alert-dismissible fade show position-fixed top-0 end-0 m-3" style="z-index: 9999;" role="alert">
                <i class="${icon} me-2"></i>
                ${message}
                <button type="button" class="btn-close" data-bs-dismiss="alert" aria-label="Close"></button>
            </div>
        `;
        
        document.body.insertAdjacentHTML('beforeend', alertHtml);
        
        // Auto-remove after 5 seconds
        setTimeout(function() {
            const alert = document.querySelector('.alert.position-fixed');
            if (alert) {
                const bsAlert = new bootstrap.Alert(alert);
                bsAlert.close();
            }
        }, 5000);
    }
};

// File upload enhancements
function initFileUpload() {
    const fileInput = document.querySelector('input[type="file"]');
    const uploadZone = document.querySelector('.upload-zone');
    
    if (fileInput && uploadZone) {
        // Prevent default drag behaviors
        ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
            uploadZone.addEventListener(eventName, preventDefaults, false);
            document.body.addEventListener(eventName, preventDefaults, false);
        });
        
        // Highlight drop area when item is dragged over it
        ['dragenter', 'dragover'].forEach(eventName => {
            uploadZone.addEventListener(eventName, highlight, false);
        });
        
        ['dragleave', 'drop'].forEach(eventName => {
            uploadZone.addEventListener(eventName, unhighlight, false);
        });
        
        // Handle dropped files
        uploadZone.addEventListener('drop', handleDrop, false);
        
        function preventDefaults(e) {
            e.preventDefault();
            e.stopPropagation();
        }
        
        function highlight() {
            uploadZone.classList.add('drag-over');
        }
        
        function unhighlight() {
            uploadZone.classList.remove('drag-over');
        }
        
        function handleDrop(e) {
            const dt = e.dataTransfer;
            const files = dt.files;
            
            if (files.length > 0) {
                const file = files[0];
                const validation = TrafficAnalysis.validateVideoFile(file);
                
                if (validation.valid) {
                    fileInput.files = files;
                    // Trigger change event
                    const event = new Event('change', { bubbles: true });
                    fileInput.dispatchEvent(event);
                } else {
                    TrafficAnalysis.showNotification(validation.error, 'error');
                }
            }
        }
    }
}

// Initialize file upload when page loads
document.addEventListener('DOMContentLoaded', initFileUpload);

// Progress tracking
function trackProgress(processId) {
    const progressContainer = document.getElementById('progressContainer');
    const progressBar = document.getElementById('progressBar');
    const progressText = document.getElementById('progressText');
    
    if (!progressContainer || !progressBar || !progressText) {
        return;
    }
    
    progressContainer.classList.remove('d-none');
    
    let progress = 0;
    const interval = setInterval(() => {
        // Simulate progress - in real implementation, this would check actual progress
        progress += Math.random() * 10;
        
        if (progress >= 95) {
            progress = 95; // Don't go to 100% until actually complete
        }
        
        progressBar.style.width = progress + '%';
        progressText.textContent = Math.round(progress) + '%';
        
        // Check if processing is complete
        if (processId) {
            checkProcessingStatus(processId).then(status => {
                if (status.completed) {
                    progress = 100;
                    progressBar.style.width = '100%';
                    progressText.textContent = '100%';
                    clearInterval(interval);
                    
                    setTimeout(() => {
                        window.location.href = status.redirectUrl || '/results/' + processId;
                    }, 1000);
                }
            });
        }
    }, 1000);
    
    return interval;
}

// Check processing status
async function checkProcessingStatus(processId) {
    try {
        const response = await fetch(`/api/processing_status/${processId}`);
        const data = await response.json();
        return data;
    } catch (error) {
        console.error('Error checking processing status:', error);
        return { completed: false };
    }
}

// Video player enhancements
function enhanceVideoPlayers() {
    const videoElements = document.querySelectorAll('video');
    
    videoElements.forEach(video => {
        video.addEventListener('loadstart', function() {
            this.parentElement.classList.add('loading');
        });
        
        video.addEventListener('canplay', function() {
            this.parentElement.classList.remove('loading');
        });
        
        video.addEventListener('error', function() {
            this.parentElement.classList.remove('loading');
            this.parentElement.innerHTML = `
                <div class="alert alert-warning text-center">
                    <i class="fas fa-exclamation-triangle me-2"></i>
                    Unable to load video. Please try downloading the file instead.
                </div>
            `;
        });
    });
}

// Initialize video enhancements
document.addEventListener('DOMContentLoaded', enhanceVideoPlayers);

// Export utility functions globally
window.TrafficAnalysis = TrafficAnalysis;
window.trackProgress = trackProgress;
