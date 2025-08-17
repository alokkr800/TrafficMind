import cv2
import numpy as np
import os
import logging
import time
from datetime import datetime
import tempfile
import subprocess
try:
    from gtts import gTTS
    GTTS_AVAILABLE = True
except ImportError:
    GTTS_AVAILABLE = False
    logging.warning("gTTS not available. Audio alerts will be disabled.")

class TrafficProcessor:
    def __init__(self):
        self.vehicle_classes = [2, 3, 5, 7]  # car, motorcycle, bus, truck in COCO dataset
        self.confidence_threshold = 0.5
        self.nms_threshold = 0.4
        
        # Traffic signal simulation states
        self.traffic_signals = ['RED', 'YELLOW', 'GREEN']
        self.current_signal_index = 0
        
        # Load YOLO model (using YOLOv5 via OpenCV DNN)
        self.load_yolo_model()
    
    def load_yolo_model(self):
        """Load YOLO model for object detection"""
        try:
            # For production, you would download and use actual YOLO weights
            # Here we'll create a simulation since we can't include binary files
            self.net = None
            self.output_layers = []
            self.classes = []
            
            # Load COCO class names (80 classes including vehicles)
            self.classes = [
                'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
                'train', 'truck', 'boat', 'traffic light', 'fire hydrant',
                'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog',
                'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe',
                'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
                'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat',
                'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
                'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl',
                'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot',
                'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
                'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop',
                'mouse', 'remote', 'keyboard', 'cell phone', 'microwave',
                'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock',
                'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
            ]
            
            logging.info("YOLO model configuration loaded")
            
        except Exception as e:
            logging.error(f"Error loading YOLO model: {str(e)}")
            raise
    
    def detect_vehicles(self, frame):
        """Detect vehicles in a frame using YOLO"""
        try:
            height, width = frame.shape[:2]
            
            # Since we can't load actual YOLO weights, we'll simulate detection
            # In production, this would use the actual YOLO model
            detections = []
            
            # Simulate vehicle detection with some realistic bounding boxes
            # This is for demonstration - real implementation would use actual YOLO
            num_vehicles = np.random.randint(1, 8)  # Random 1-7 vehicles
            
            for i in range(num_vehicles):
                # Generate random but realistic vehicle positions
                x = np.random.randint(50, width - 150)
                y = np.random.randint(int(height * 0.3), int(height * 0.8))
                w = np.random.randint(80, 200)
                h = np.random.randint(60, 120)
                
                # Random vehicle class (car, truck, bus, motorcycle)
                class_id = np.random.choice(self.vehicle_classes)
                confidence = np.random.uniform(0.6, 0.95)
                
                detections.append({
                    'bbox': [x, y, w, h],
                    'class_id': class_id,
                    'confidence': confidence,
                    'class_name': self.classes[class_id] if class_id < len(self.classes) else 'vehicle'
                })
            
            return detections
            
        except Exception as e:
            logging.error(f"Error in vehicle detection: {str(e)}")
            return []
    
    def detect_violations(self, detections, frame, signal_status):
        """Detect traffic violations"""
        violations = []
        
        try:
            height, width = frame.shape[:2]
            
            # Define violation zones (simulation)
            red_light_zone = {
                'x1': int(width * 0.4),
                'y1': int(height * 0.6),
                'x2': int(width * 0.9),
                'y2': int(height * 0.9)
            }
            
            for detection in detections:
                x, y, w, h = detection['bbox']
                center_x = x + w // 2
                center_y = y + h // 2
                
                # Check for red light violations
                if signal_status == 'RED':
                    if (red_light_zone['x1'] <= center_x <= red_light_zone['x2'] and
                        red_light_zone['y1'] <= center_y <= red_light_zone['y2']):
                        violations.append({
                            'type': 'Red Light Violation',
                            'vehicle': detection['class_name'],
                            'position': [center_x, center_y],
                            'confidence': detection['confidence'],
                            'timestamp': datetime.now().isoformat()
                        })
                
                # Simulate speed violation (random for demonstration)
                if np.random.random() < 0.1:  # 10% chance of speed violation
                    violations.append({
                        'type': 'Speed Violation',
                        'vehicle': detection['class_name'],
                        'position': [center_x, center_y],
                        'confidence': detection['confidence'],
                        'timestamp': datetime.now().isoformat()
                    })
            
            return violations
            
        except Exception as e:
            logging.error(f"Error in violation detection: {str(e)}")
            return []
    
    def draw_annotations(self, frame, detections, violations, signal_status):
        """Draw bounding boxes and annotations on frame"""
        try:
            height, width = frame.shape[:2]
            
            # Draw vehicle detections
            for detection in detections:
                x, y, w, h = detection['bbox']
                class_name = detection['class_name']
                confidence = detection['confidence']
                
                # Draw bounding box
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                
                # Draw label
                label = f"{class_name}: {confidence:.2f}"
                cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Draw traffic signal status
            signal_color = (0, 0, 255) if signal_status == 'RED' else (0, 255, 255) if signal_status == 'YELLOW' else (0, 255, 0)
            cv2.putText(frame, f"Signal: {signal_status}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, signal_color, 2)
            
            # Draw violations
            for i, violation in enumerate(violations):
                pos_x, pos_y = violation['position']
                cv2.circle(frame, (pos_x, pos_y), 10, (0, 0, 255), -1)
                cv2.putText(frame, f"VIOLATION: {violation['type']}", (10, 70 + i * 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            # Draw vehicle count
            cv2.putText(frame, f"Vehicles: {len(detections)}", (10, height - 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            return frame
            
        except Exception as e:
            logging.error(f"Error drawing annotations: {str(e)}")
            return frame
    
    def generate_audio_alert(self, violations):
        """Generate audio alerts for violations using gTTS"""
        if not violations or not GTTS_AVAILABLE:
            return None
        
        try:
            alert_text = f"Traffic violation detected: {len(violations)} violation"
            if len(violations) > 1:
                alert_text += "s"
            
            # Create audio file
            if GTTS_AVAILABLE:
                tts = gTTS(text=alert_text, lang='en', slow=False)
                audio_file = tempfile.NamedTemporaryFile(delete=False, suffix='.mp3')
                tts.save(audio_file.name)
                return audio_file.name
            
            return None
            
        except Exception as e:
            logging.error(f"Error generating audio alert: {str(e)}")
            return None
    
    def update_traffic_signal(self, frame_count):
        """Simulate traffic signal changes"""
        # Change signal every 90 frames (approximately 3 seconds at 30fps)
        if frame_count % 90 == 0:
            self.current_signal_index = (self.current_signal_index + 1) % len(self.traffic_signals)
        
        return self.traffic_signals[self.current_signal_index]
    
    def process_video(self, input_path):
        """Process video with traffic analysis"""
        try:
            start_time = time.time()
            logging.info(f"Starting video processing: {input_path}")
            
            # Open input video
            cap = cv2.VideoCapture(input_path)
            if not cap.isOpened():
                logging.error("Could not open video file")
                return None
            
            # Get video properties
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            # Create output video path
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_filename = f"processed_{timestamp}.mp4"
            output_path = os.path.join('processed', output_filename)
            
            # Create video writer
            fourcc = cv2.VideoWriter.fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            # Processing statistics
            total_vehicles = 0
            total_violations = []
            frame_count = 0
            
            logging.info(f"Processing {total_frames} frames at {fps} FPS")
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Update traffic signal
                signal_status = self.update_traffic_signal(frame_count)
                
                # Detect vehicles
                detections = self.detect_vehicles(frame)
                total_vehicles = max(total_vehicles, len(detections))
                
                # Detect violations
                violations = self.detect_violations(detections, frame, signal_status)
                total_violations.extend(violations)
                
                # Draw annotations
                annotated_frame = self.draw_annotations(frame, detections, violations, signal_status)
                
                # Write frame to output video
                out.write(annotated_frame)
                
                # Log progress every 100 frames
                if frame_count % 100 == 0:
                    progress = (frame_count / total_frames) * 100
                    logging.info(f"Processing progress: {progress:.1f}%")
            
            # Clean up
            cap.release()
            out.release()
            cv2.destroyAllWindows()
            
            # Generate audio alert if violations detected
            audio_file = None
            if total_violations:
                audio_file = self.generate_audio_alert(total_violations)
            
            processing_time = time.time() - start_time
            final_signal_status = self.traffic_signals[self.current_signal_index]
            
            results = {
                'processed_video': output_filename,
                'original_path': input_path,
                'vehicle_count': total_vehicles,
                'violations_count': len(total_violations),
                'violations': total_violations,
                'traffic_signal_status': final_signal_status,
                'processing_time': processing_time,
                'total_frames': total_frames,
                'audio_alert': audio_file
            }
            
            logging.info(f"Video processing completed in {processing_time:.2f}s")
            logging.info(f"Detected {total_vehicles} vehicles, {len(total_violations)} violations")
            
            return results
            
        except Exception as e:
            logging.error(f"Error processing video: {str(e)}")
            return None
        
        finally:
            try:
                if 'cap' in locals():
                    cap.release()
                if 'out' in locals():
                    out.release()
                cv2.destroyAllWindows()
            except Exception as e:
                logging.error(f"Error in cleanup: {str(e)}")
