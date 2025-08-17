import os
import logging
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, send_file
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy.orm import DeclarativeBase
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.utils import secure_filename
import cv2
from traffic_processor import TrafficProcessor
import tempfile
import shutil
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.DEBUG)

class Base(DeclarativeBase):
    pass

db = SQLAlchemy(model_class=Base)

# Create the app
app = Flask(__name__)
app.secret_key = os.environ.get("SESSION_SECRET", "dev-secret-key-change-in-production")
app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1, x_host=1)

# Configure upload settings
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['PROCESSED_FOLDER'] = 'processed'
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'wmv', 'flv', 'webm'}

# Configure the database
app.config["SQLALCHEMY_DATABASE_URI"] = os.environ.get("DATABASE_URL", "sqlite:///traffic_analysis.db")
app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {
    "pool_recycle": 300,
    "pool_pre_ping": True,
}

# Initialize the app with the extension
db.init_app(app)

# Create upload and processed directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['PROCESSED_FOLDER'], exist_ok=True)

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_video_info(filepath):
    """Get video information using OpenCV"""
    try:
        cap = cv2.VideoCapture(filepath)
        if not cap.isOpened():
            return None
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps if fps > 0 else 0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        cap.release()
        
        return {
            'fps': fps,
            'frame_count': frame_count,
            'duration': duration,
            'width': width,
            'height': height
        }
    except Exception as e:
        logging.error(f"Error getting video info: {str(e)}")
        return None

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/upload')
def upload():
    return render_template('upload.html')

@app.route('/create_demo_video')
def create_demo_video():
    """Create a demo video for testing purposes"""
    try:
        import cv2
        import numpy as np
        
        # Create a simple demo video with moving rectangles (simulating vehicles)
        demo_filename = f"demo_traffic_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
        demo_path = os.path.join(app.config['UPLOAD_FOLDER'], demo_filename)
        
        # Video properties
        width, height = 640, 480
        fps = 30
        duration = 5  # 5 seconds
        total_frames = fps * duration
        
        # Create video writer
        fourcc = cv2.VideoWriter.fourcc(*'mp4v')
        out = cv2.VideoWriter(demo_path, fourcc, fps, (width, height))
        
        for frame_num in range(total_frames):
            # Create a frame with a road background
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:] = (50, 50, 50)  # Dark gray road
            
            # Draw road lines
            cv2.line(frame, (0, height//2), (width, height//2), (255, 255, 255), 2)
            cv2.line(frame, (width//2, 0), (width//2, height), (255, 255, 0), 3)
            
            # Add moving vehicles (rectangles)
            vehicle1_x = (frame_num * 3) % (width + 100) - 50
            vehicle2_x = width - ((frame_num * 2) % (width + 80))
            
            if 0 <= vehicle1_x <= width - 60:
                cv2.rectangle(frame, (vehicle1_x, height//2 - 40), 
                            (vehicle1_x + 60, height//2 - 10), (0, 0, 255), -1)
                cv2.putText(frame, "CAR", (vehicle1_x + 10, height//2 - 20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            if 0 <= vehicle2_x <= width - 80:
                cv2.rectangle(frame, (vehicle2_x, height//2 + 10), 
                            (vehicle2_x + 80, height//2 + 40), (0, 255, 0), -1)
                cv2.putText(frame, "TRUCK", (vehicle2_x + 10, height//2 + 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Add traffic light simulation
            signal_color = ["RED", "YELLOW", "GREEN"][((frame_num // 30) % 3)]
            signal_rgb = {"RED": (0, 0, 255), "YELLOW": (0, 255, 255), "GREEN": (0, 255, 0)}[signal_color]
            cv2.circle(frame, (50, 50), 20, signal_rgb, -1)
            cv2.putText(frame, signal_color, (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            out.write(frame)
        
        out.release()
        cv2.destroyAllWindows()
        
        flash(f'Demo video created: {demo_filename}', 'success')
        return jsonify({'success': True, 'filename': demo_filename, 'path': demo_path})
        
    except Exception as e:
        logging.error(f"Error creating demo video: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/process_video', methods=['POST'])
def process_video():
    try:
        if 'video' not in request.files:
            flash('No video file selected', 'error')
            return redirect(url_for('upload'))
        
        file = request.files['video']
        if file.filename == '':
            flash('No video file selected', 'error')
            return redirect(url_for('upload'))
        
        if not allowed_file(file.filename):
            flash('Invalid file type. Please upload a video file (mp4, avi, mov, mkv, wmv, flv, webm)', 'error')
            return redirect(url_for('upload'))
        
        # Save uploaded file
        if not file.filename:
            flash('Invalid filename', 'error')
            return redirect(url_for('upload'))
        
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Validate video file
        video_info = get_video_info(filepath)
        if not video_info:
            os.remove(filepath)
            flash('Invalid video file or corrupted file', 'error')
            return redirect(url_for('upload'))
        
        logging.info(f"Video uploaded: {filename}, Duration: {video_info['duration']:.2f}s")
        
        # Process video with traffic analysis
        processor = TrafficProcessor()
        try:
            results = processor.process_video(filepath)
            
            if not results:
                flash('Error processing video. Please try again.', 'error')
                return redirect(url_for('upload'))
            
            # Save results to session or database for results page
            from models import VideoAnalysis
            analysis = VideoAnalysis()
            analysis.original_filename = filename  # Use the saved filename with timestamp
            analysis.processed_filename = results.get('processed_video')
            analysis.vehicle_count = results.get('vehicle_count', 0)
            analysis.violations_detected = results.get('violations_count', 0)
            analysis.traffic_signal_status = results.get('traffic_signal_status', 'Unknown')
            analysis.processing_time = results.get('processing_time', 0)
            analysis.analysis_data = str(results)
            analysis.processing_completed = datetime.now()
            
            db.session.add(analysis)
            db.session.commit()
            
            return redirect(url_for('results', analysis_id=analysis.id))
            
        except Exception as e:
            logging.error(f"Error processing video: {str(e)}")
            flash('Error processing video. Please try again.', 'error')
            return redirect(url_for('upload'))
    
    except Exception as e:
        logging.error(f"Error in process_video: {str(e)}")
        flash('An unexpected error occurred. Please try again.', 'error')
        return redirect(url_for('upload'))

@app.route('/results/<int:analysis_id>')
def results(analysis_id):
    try:
        from models import VideoAnalysis
        analysis = VideoAnalysis.query.get_or_404(analysis_id)
        
        # Check if processed files exist
        processed_video_path = os.path.join(app.config['PROCESSED_FOLDER'], analysis.processed_filename) if analysis.processed_filename else None
        
        return render_template('results.html', 
                             analysis=analysis,
                             processed_video_exists=processed_video_path and os.path.exists(processed_video_path))
    
    except Exception as e:
        logging.error(f"Error in results: {str(e)}")
        flash('Error loading results. Please try again.', 'error')
        return redirect(url_for('home'))

@app.route('/download/<path:filename>')
def download_file(filename):
    try:
        # Check both uploads and processed folders
        file_path = None
        if os.path.exists(os.path.join(app.config['PROCESSED_FOLDER'], filename)):
            file_path = os.path.join(app.config['PROCESSED_FOLDER'], filename)
        elif os.path.exists(os.path.join(app.config['UPLOAD_FOLDER'], filename)):
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        if file_path:
            return send_file(file_path, as_attachment=True)
        else:
            flash('File not found', 'error')
            return redirect(url_for('home'))
    
    except Exception as e:
        logging.error(f"Error downloading file: {str(e)}")
        flash('Error downloading file', 'error')
        return redirect(url_for('home'))

@app.route('/view/<path:filename>')
def view_file(filename):
    """View/stream files in browser (videos, images)"""
    try:
        # Check both upload and processed directories
        file_path = None
        if os.path.exists(os.path.join(app.config['PROCESSED_FOLDER'], filename)):
            file_path = os.path.join(app.config['PROCESSED_FOLDER'], filename)
        elif os.path.exists(os.path.join(app.config['UPLOAD_FOLDER'], filename)):
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        if file_path:
            return send_file(file_path)
        else:
            abort(404)
            
    except Exception as e:
        logging.error(f"Error viewing file: {str(e)}")
        abort(404)

@app.route('/api/processing_status/<int:analysis_id>')
def processing_status(analysis_id):
    """API endpoint to check processing status"""
    try:
        from models import VideoAnalysis
        analysis = VideoAnalysis.query.get_or_404(analysis_id)
        
        return jsonify({
            'status': 'completed' if analysis.processed_filename else 'processing',
            'vehicle_count': analysis.vehicle_count,
            'violations_detected': analysis.violations_detected,
            'processing_time': analysis.processing_time
        })
    
    except Exception as e:
        logging.error(f"Error getting processing status: {str(e)}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/violation_images/<int:analysis_id>')
def violation_images(analysis_id):
    """Display violation images for an analysis"""
    try:
        from models import VideoAnalysis
        import json
        
        analysis = VideoAnalysis.query.get_or_404(analysis_id)
        
        # Parse analysis data to get violation images
        violation_images = []
        if analysis.analysis_data:
            try:
                analysis_results = eval(analysis.analysis_data)  # In production, use json.loads
                violation_images = analysis_results.get('violation_images', [])
                
                # If no violation images in data, check if they exist in processed folder
                if not violation_images and analysis.processed_filename:
                    # Look for violation images based on the processed filename pattern
                    base_name = analysis.processed_filename.replace('processed_', '').replace('.mp4', '')
                    
                    # Find all violation images for this analysis
                    import glob
                    pattern = os.path.join(app.config['PROCESSED_FOLDER'], f'violation_{base_name}_frame_*.jpg')
                    found_images = glob.glob(pattern)
                    violation_images = [os.path.basename(img) for img in found_images]
                    
            except Exception as e:
                logging.error(f"Error parsing analysis data: {str(e)}")
                
                # Fallback: try to find violation images by pattern
                if analysis.processed_filename:
                    base_name = analysis.processed_filename.replace('processed_', '').replace('.mp4', '')
                    import glob
                    pattern = os.path.join(app.config['PROCESSED_FOLDER'], f'violation_{base_name}_frame_*.jpg')
                    found_images = glob.glob(pattern)
                    violation_images = [os.path.basename(img) for img in found_images]
        
        return render_template('violation_images.html', 
                             analysis=analysis,
                             violation_images=violation_images)
    
    except Exception as e:
        logging.error(f"Error loading violation images: {str(e)}")
        flash('Error loading violation images', 'error')
        return redirect(url_for('home'))

@app.errorhandler(413)
def too_large(e):
    flash('File too large. Maximum size is 500MB.', 'error')
    return redirect(url_for('upload'))

@app.errorhandler(404)
def not_found(e):
    return render_template('404.html'), 404

@app.errorhandler(500)
def server_error(e):
    logging.error(f"Server error: {str(e)}")
    return render_template('500.html'), 500

with app.app_context():
    import models
    db.create_all()

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
