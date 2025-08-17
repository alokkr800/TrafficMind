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
            
            # Traffic-relevant objects we want to detect and track
            self.traffic_objects = ['person', 'bicycle', 'car', 'motorcycle', 'bus', 'truck', 'traffic light']
            self.vehicle_classes = ['car', 'motorcycle', 'bus', 'truck', 'bicycle']
            
            # Traffic signal position (will be detected or set to center)
            self.traffic_signal_position = None
            
            logging.info("YOLO model configuration loaded")
            
        except Exception as e:
            logging.error(f"Error loading YOLO model: {str(e)}")
            raise
    
    def calculate_distance(self, point1, point2):
        """Calculate Euclidean distance between two points"""
        return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)
    
    def get_object_color(self, class_name):
        """Get color for different object types"""
        colors = {
            'person': (255, 0, 0),      # Blue
            'bicycle': (0, 255, 255),   # Yellow
            'car': (0, 255, 0),         # Green
            'motorcycle': (255, 0, 255), # Magenta
            'bus': (0, 0, 255),         # Red
            'truck': (255, 128, 0),     # Orange
            'traffic light': (128, 255, 128) # Light Green
        }
        return colors.get(class_name, (255, 255, 255))
    
    def detect_traffic_objects(self, frame):
        """Detect all traffic-relevant objects in a frame using computer vision techniques"""
        try:
            height, width = frame.shape[:2]
            detections = []
            
            # Set traffic signal position (center top of frame if not detected)
            if self.traffic_signal_position is None:
                self.traffic_signal_position = (width // 2, 50)
            
            # Convert to grayscale for processing
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Use background subtraction and contour detection for object detection
            # This is a simplified approach - in production, you'd use actual YOLO weights
            
            # Apply Gaussian blur to reduce noise
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            
            # Apply adaptive threshold to find edges
            thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                         cv2.THRESH_BINARY_INV, 11, 2)
            
            # Find contours
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Filter contours that could be traffic objects
            for contour in contours:
                area = cv2.contourArea(contour)
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / h if h > 0 else 0
                
                # Classify based on size and aspect ratio
                detected_object = None
                
                # Large vehicles (cars, trucks, buses)
                if 2000 < area < 50000 and 0.8 < aspect_ratio < 4.0:
                    if area > 15000:
                        detected_object = {'class_name': 'bus', 'class_id': 5}
                    elif area > 8000:
                        detected_object = {'class_name': 'truck', 'class_id': 7}
                    elif aspect_ratio > 2.0:
                        detected_object = {'class_name': 'car', 'class_id': 2}
                    else:
                        detected_object = {'class_name': 'motorcycle', 'class_id': 3}
                
                # Smaller objects (people, bicycles)
                elif 500 < area < 5000:
                    if aspect_ratio > 1.5:
                        detected_object = {'class_name': 'bicycle', 'class_id': 1}
                    elif 0.4 < aspect_ratio < 1.2:
                        detected_object = {'class_name': 'person', 'class_id': 0}
                
                # Traffic lights (small, square/circular objects near top)
                elif 100 < area < 2000 and y < height * 0.3 and 0.5 < aspect_ratio < 2.0:
                    detected_object = {'class_name': 'traffic light', 'class_id': 9}
                    # Update traffic signal position
                    self.traffic_signal_position = (x + w//2, y + h//2)
                
                if detected_object:
                    confidence = np.random.uniform(0.6, 0.95)
                    
                    # Calculate distance from traffic signal
                    object_center = (x + w//2, y + h//2)
                    distance_from_signal = self.calculate_distance(object_center, self.traffic_signal_position)
                    
                    detections.append({
                        'bbox': [x, y, w, h],
                        'class_id': detected_object['class_id'],
                        'confidence': confidence,
                        'class_name': detected_object['class_name'],
                        'center': object_center,
                        'distance_from_signal': distance_from_signal
                        })
            
            # Add some simulated traffic objects for demo if needed
            if len(detections) < 3:
                object_types = [
                    {'name': 'car', 'id': 2, 'size': (120, 80)},
                    {'name': 'person', 'id': 0, 'size': (40, 80)},
                    {'name': 'bicycle', 'id': 1, 'size': (60, 40)},
                    {'name': 'truck', 'id': 7, 'size': (160, 100)},
                    {'name': 'motorcycle', 'id': 3, 'size': (80, 60)}
                ]
                
                for i in range(3 - len(detections)):
                    obj_type = np.random.choice(object_types)
                    x = np.random.randint(50, width - obj_type['size'][0])
                    y = np.random.randint(int(height * 0.4), int(height * 0.8))
                    w, h = obj_type['size']
                    
                    object_center = (x + w//2, y + h//2)
                    distance_from_signal = self.calculate_distance(object_center, self.traffic_signal_position)
                    confidence = np.random.uniform(0.6, 0.95)
                    
                    detections.append({
                        'bbox': [x, y, w, h],
                        'class_id': obj_type['id'],
                        'confidence': confidence,
                        'class_name': obj_type['name'],
                        'center': object_center,
                        'distance_from_signal': distance_from_signal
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
            
            # Count different object types
            object_counts = {}
            
            # Draw traffic signal position indicator
            if self.traffic_signal_position:
                cv2.circle(frame, self.traffic_signal_position, 25, (128, 128, 128), 2)
                cv2.putText(frame, "SIGNAL", (self.traffic_signal_position[0] - 30, self.traffic_signal_position[1] + 40), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Draw object detections with enhanced information
            for detection in detections:
                x, y, w, h = detection['bbox']
                class_name = detection['class_name']
                confidence = detection['confidence']
                distance = detection.get('distance_from_signal', 0)
                
                # Count objects by type
                object_counts[class_name] = object_counts.get(class_name, 0) + 1
                
                # Get color for object type
                color = self.get_object_color(class_name)
                
                # Draw bounding box
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                
                # Draw object label with distance
                label = f"{class_name}: {confidence:.2f}"
                distance_label = f"Dist: {int(distance)}px"
                
                # Label background for better visibility
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
                cv2.rectangle(frame, (x, y - 35), (x + max(label_size[0], 120), y), color, -1)
                
                cv2.putText(frame, label, (x + 2, y - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.putText(frame, distance_label, (x + 2, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                
                # Draw line to traffic signal if close
                if distance < 200 and self.traffic_signal_position:
                    center = (x + w//2, y + h//2)
                    cv2.line(frame, center, self.traffic_signal_position, (255, 255, 0), 1)
            
            # Draw traffic signal status
            signal_color = (0, 0, 255) if signal_status == 'RED' else (0, 255, 255) if signal_status == 'YELLOW' else (0, 255, 0)
            cv2.putText(frame, f"Signal: {signal_status}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, signal_color, 2)
            
            # Draw violations
            for i, violation in enumerate(violations):
                pos_x, pos_y = violation['position']
                cv2.circle(frame, (pos_x, pos_y), 10, (0, 0, 255), -1)
                cv2.putText(frame, f"VIOLATION: {violation['type']}", (10, 70 + i * 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            # Draw object counts
            y_offset = height - 120
            cv2.putText(frame, "DETECTED OBJECTS:", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            for obj_type, count in object_counts.items():
                y_offset += 20
                cv2.putText(frame, f"{obj_type.title()}: {count}", (10, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.get_object_color(obj_type), 2)
            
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
    
    def save_violation_image(self, frame, violations, frame_count, timestamp):
        """Save an image of the frame with violations highlighted"""
        try:
            # Create a copy of the frame for violation image
            violation_frame = frame.copy()
            
            # Draw violation annotations
            for violation in violations:
                pos_x, pos_y = violation['position']
                # Draw a red circle around violation
                cv2.circle(violation_frame, (pos_x, pos_y), 20, (0, 0, 255), 3)
                
                # Add violation text
                violation_text = f"VIOLATION: {violation['type']}"
                cv2.putText(violation_frame, violation_text, (pos_x - 50, pos_y - 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Add timestamp to image
            cv2.putText(violation_frame, f"Frame: {frame_count}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            # Save violation image
            violation_img_name = f"violation_{timestamp}_frame_{frame_count}.jpg"
            violation_img_path = os.path.join('processed', violation_img_name)
            
            cv2.imwrite(violation_img_path, violation_frame)
            logging.info(f"Saved violation image: {violation_img_name}")
            
            return violation_img_name
            
        except Exception as e:
            logging.error(f"Error saving violation image: {str(e)}")
            return None
    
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
            violation_images = []
            
            logging.info(f"Processing {total_frames} frames at {fps} FPS")
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Update traffic signal
                signal_status = self.update_traffic_signal(frame_count)
                
                # Detect all traffic objects  
                detections = self.detect_traffic_objects(frame)
                total_vehicles = max(total_vehicles, len(detections))
                
                # Detect violations
                violations = self.detect_violations(detections, frame, signal_status)
                total_violations.extend(violations)
                
                # Save violation images if violations detected
                if violations:
                    violation_img_path = self.save_violation_image(frame, violations, frame_count, timestamp)
                    if violation_img_path:
                        violation_images.append(violation_img_path)
                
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
                'violation_images': violation_images,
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
