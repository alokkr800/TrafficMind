from app import db
from datetime import datetime

class VideoAnalysis(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    original_filename = db.Column(db.String(255), nullable=False)
    processed_filename = db.Column(db.String(255))
    upload_timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    processing_completed = db.Column(db.DateTime)
    vehicle_count = db.Column(db.Integer, default=0)
    violations_detected = db.Column(db.Integer, default=0)
    traffic_signal_status = db.Column(db.String(50), default='Unknown')
    processing_time = db.Column(db.Float, default=0.0)
    analysis_data = db.Column(db.Text)  # Store detailed analysis results as JSON
    
    def __repr__(self):
        return f'<VideoAnalysis {self.id}: {self.original_filename}>'
    
    @property
    def duration_formatted(self):
        """Format processing time in a readable format"""
        if self.processing_time:
            minutes = int(self.processing_time // 60)
            seconds = int(self.processing_time % 60)
            return f"{minutes}m {seconds}s" if minutes > 0 else f"{seconds}s"
        return "N/A"
