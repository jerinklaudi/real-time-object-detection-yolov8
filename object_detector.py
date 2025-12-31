"""
Real-Time Object Detection System using YOLOv8
Optimized for standalone use and Flutter integration
"""

import cv2
import numpy as np
from ultralytics import YOLO
import json
from flask import Flask, request, jsonify
from flask_cors import CORS
import base64
import io
from PIL import Image

class ObjectDetector:
    def __init__(self, model_path='yolov8s.pt', conf_threshold=0.5):
        """
        Initialize the object detector
        
        Args:
            model_path: Path to YOLO model (yolov8n.pt, yolov8s.pt, yolov8m.pt, etc.)
            conf_threshold: Confidence threshold for detections
        """
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.class_names = self.model.names
        
    def detect_objects(self, frame):
        """
        Detect objects in a frame
        
        Args:
            frame: Input image/frame (numpy array)
            
        Returns:
            Annotated frame and detection results
        """
        # Run inference
        results = self.model(frame, conf=self.conf_threshold)[0]
        
        # Get detections
        detections = []
        annotated_frame = frame.copy()
        
        for box in results.boxes:
            # Extract box coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confidence = float(box.conf[0])
            class_id = int(box.cls[0])
            class_name = self.class_names[class_id]
            
            # Store detection info
            detection = {
                'class_name': class_name,
                'confidence': confidence,
                'bbox': {
                    'x1': x1,
                    'y1': y1,
                    'x2': x2,
                    'y2': y2
                }
            }
            detections.append(detection)
            
            # Draw bounding box
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label with background
            label = f'{class_name}: {confidence:.2f}'
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(annotated_frame, (x1, y1 - label_h - 10), (x1 + label_w, y1), (0, 255, 0), -1)
            cv2.putText(annotated_frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        return annotated_frame, detections
    
    def detect_from_image_path(self, image_path):
        """
        Detect objects from an image file
        
        Args:
            image_path: Path to image file
            
        Returns:
            Annotated frame and detection results
        """
        frame = cv2.imread(image_path)
        return self.detect_objects(frame)
    
    def detect_from_webcam(self, camera_index=0):
        """
        Run real-time detection from webcam
        
        Args:
            camera_index: Camera device index (0 for default camera)
        """
        cap = cv2.VideoCapture(camera_index)
        
        print("Press 'q' to quit")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect objects
            annotated_frame, detections = self.detect_objects(frame)
            
            # Display FPS
            cv2.putText(annotated_frame, f'Objects: {len(detections)}', 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Show frame
            cv2.imshow('Object Detection', annotated_frame)
            
            # Break on 'q' key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()


# Flask API for Flutter Integration
app = Flask(__name__)
CORS(app)  # Enable CORS for Flutter

# Initialize detector
detector = ObjectDetector(model_path='yolov8s.pt', conf_threshold=0.5)

@app.route('/detect', methods=['POST'])
def detect_api():
    """
    API endpoint for object detection
    Accepts base64 encoded image or image file
    """
    try:
        # Check if image is sent as file
        if 'image' in request.files:
            file = request.files['image']
            image = Image.open(io.BytesIO(file.read()))
            frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Check if image is sent as base64
        elif 'image_base64' in request.json:
            image_data = base64.b64decode(request.json['image_base64'])
            image = Image.open(io.BytesIO(image_data))
            frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        else:
            return jsonify({'error': 'No image provided'}), 400
        
        # Detect objects
        annotated_frame, detections = detector.detect_objects(frame)
        
        # Encode annotated frame to base64
        _, buffer = cv2.imencode('.jpg', annotated_frame)
        annotated_base64 = base64.b64encode(buffer).decode('utf-8')
        
        # Return results
        return jsonify({
            'success': True,
            'detections': detections,
            'annotated_image': annotated_base64,
            'num_objects': len(detections)
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'model': 'yolov8s'})

@app.route('/classes', methods=['GET'])
def get_classes():
    """Get available object classes"""
    return jsonify({'classes': list(detector.class_names.values())})


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Object Detection System')
    parser.add_argument('--mode', type=str, default='webcam', 
                       choices=['webcam', 'image', 'api'],
                       help='Detection mode: webcam, image, or api')
    parser.add_argument('--image', type=str, help='Path to input image (for image mode)')
    parser.add_argument('--model', type=str, default='yolov8s.pt', 
                       help='Path to YOLO model')
    parser.add_argument('--conf', type=float, default=0.5, 
                       help='Confidence threshold')
    parser.add_argument('--port', type=int, default=5000, 
                       help='API port (for api mode)')
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = ObjectDetector(model_path=args.model, conf_threshold=args.conf)
    
    if args.mode == 'webcam':
        print("Starting webcam detection...")
        detector.detect_from_webcam()
    
    elif args.mode == 'image':
        if not args.image:
            print("Error: Please provide --image path")
        else:
            print(f"Detecting objects in {args.image}...")
            annotated_frame, detections = detector.detect_from_image_path(args.image)
            
            # Print detections
            print(f"\nFound {len(detections)} objects:")
            for det in detections:
                print(f"  - {det['class_name']}: {det['confidence']:.2f}")
            
            # Show result
            cv2.imshow('Detection Result', annotated_frame)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    
    elif args.mode == 'api':
        print(f"Starting API server on port {args.port}...")
        print(f"API endpoints:")
        print(f"  - POST http://localhost:{args.port}/detect")
        print(f"  - GET  http://localhost:{args.port}/health")
        print(f"  - GET  http://localhost:{args.port}/classes")
        app.run(host='0.0.0.0', port=args.port, debug=False)