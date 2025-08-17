# AI Traffic Analysis System

## Overview

This is a Flask-based web application that provides AI-powered traffic video analysis capabilities. The system allows users to upload traffic videos and performs automated analysis using computer vision techniques to detect vehicles, count traffic, identify violations, and simulate traffic signal monitoring. The application features a modern web interface with real-time processing feedback and detailed analysis results.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
- **Web Framework**: Flask with Jinja2 templating engine
- **UI Framework**: Bootstrap 5 with dark theme support and Font Awesome icons
- **Styling**: Custom CSS with gradient designs and responsive layouts
- **JavaScript**: Vanilla JavaScript for form handling, file uploads, and UI interactions
- **File Upload**: Drag-and-drop interface with file validation and preview

### Backend Architecture
- **Web Framework**: Flask with modular structure
- **Database ORM**: SQLAlchemy with declarative base model
- **File Processing**: Secure file handling with configurable upload limits (500MB max)
- **Video Processing**: OpenCV-based computer vision pipeline
- **Object Detection**: YOLO model integration for vehicle detection
- **Background Processing**: Asynchronous video analysis with progress tracking

### Data Storage Solutions
- **Primary Database**: SQLite for development with PostgreSQL compatibility
- **File Storage**: Local filesystem with organized upload and processed directories
- **Session Management**: Flask sessions with configurable secret keys
- **Analysis Data**: JSON storage for detailed analysis results within database

### Core Processing Components
- **TrafficProcessor Class**: Handles YOLO model loading and vehicle detection
- **Vehicle Classification**: Supports cars, motorcycles, buses, and trucks (COCO dataset classes)
- **Traffic Signal Simulation**: Simulated traffic light states for violation detection
- **Video Analysis Pipeline**: Frame-by-frame processing with confidence thresholds

### Data Models
- **VideoAnalysis Model**: Tracks uploaded videos, processing status, vehicle counts, violations, and analysis metadata
- **Timestamp Tracking**: Upload time, processing completion, and duration metrics
- **Analysis Results**: Structured storage of detection results and traffic statistics

## External Dependencies

### Core Web Dependencies
- **Flask**: Web application framework
- **Flask-SQLAlchemy**: Database ORM integration
- **Werkzeug**: WSGI utilities and file handling

### Computer Vision Dependencies
- **OpenCV (cv2)**: Video processing and computer vision operations
- **NumPy**: Numerical computations for image processing
- **YOLO Model**: Object detection (YOLOv5 via OpenCV DNN module)

### Optional Dependencies
- **gTTS (Google Text-to-Speech)**: Audio alert generation (gracefully handles absence)

### Frontend Dependencies
- **Bootstrap 5**: UI framework with dark theme
- **Font Awesome**: Icon library
- **Replit Bootstrap Theme**: Custom dark theme styling

### Development Dependencies
- **Python Logging**: Debug and error tracking
- **Tempfile**: Temporary file handling during processing
- **Subprocess**: External command execution capabilities

### Environment Configuration
- **DATABASE_URL**: Configurable database connection string
- **SESSION_SECRET**: Security key for session management
- **File Upload Limits**: Configurable size restrictions and allowed file types
- **Processing Directories**: Organized file storage structure