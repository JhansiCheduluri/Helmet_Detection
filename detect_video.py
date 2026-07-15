"""
Video/Webcam Detection script for Helmet Detection using YOLOv8
"""
import cv2
import argparse
from ultralytics import YOLO
import os
from datetime import datetime


class HelmetDetector:
    def __init__(self, model_path, conf_threshold=0.5):
        """
        Initialize helmet detector
        
        Args:
            model_path: Path to trained YOLOv8 model
            conf_threshold: Confidence threshold for detections
        """
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        
        # Define colors for bounding boxes (BGR format)
        self.colors = {
            'helmet': (0, 255, 0),        # Green - Safe
            'head': (0, 0, 255),          # Red - Danger (no helmet)
            'person': (255, 165, 0),      # Orange - Person detected
        }
    
    def draw_custom_boxes(self, frame, results):
        """
        Draw custom colored boxes with text labels on frame
        
        Args:
            frame: Input frame
            results: YOLO detection results
            
        Returns:
            Annotated frame
        """
        annotated_frame = frame.copy()
        result = results[0]
        
        for box in result.boxes:
            # Get box coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            class_name = self.model.names[cls_id]
            
            # Determine color and text based on class
            if cls_id == 0:  # head (no helmet)
                color = (0, 0, 255)  # Red
                label_text = "Helmet Not Detected"
            elif cls_id == 1:  # helmet
                color = (0, 255, 0)  # Green
                label_text = "Helmet Detected"
            else:  # person or other
                color = (255, 165, 0)  # Orange
                label_text = f"{class_name}"
            
            # Draw bounding box
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 3)
            
            # Prepare label with confidence
            label = f"{label_text} {conf:.2f}"
            
            # Get text size for background
            (label_width, label_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
            )
            
            # Draw label background
            cv2.rectangle(
                annotated_frame,
                (x1, y1 - label_height - 10),
                (x1 + label_width, y1),
                color,
                -1
            )
            
            # Draw label text
            cv2.putText(
                annotated_frame,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )
        
        return annotated_frame
    
    def detect_frame(self, frame):
        """
        Perform detection on a single frame
        
        Args:
            frame: Input frame (numpy array)
            
        Returns:
            Annotated frame with detections
        """
        # Run inference
        results = self.model(frame, conf=self.conf_threshold, verbose=False)
        
        # Get custom annotated frame
        annotated_frame = self.draw_custom_boxes(frame, results)
        
        # Count detections
        detections = results[0].boxes
        helmet_count = 0
        no_helmet_count = 0
        person_count = 0
        
        for box in detections:
            cls_id = int(box.cls[0])
            
            if cls_id == 0:
                no_helmet_count += 1
            elif cls_id == 1:
                helmet_count += 1
            elif cls_id == 2:
                person_count += 1
        
        # Add statistics to frame
        stats_text = f"Helmet: {helmet_count} | No Helmet: {no_helmet_count} | Person: {person_count}"
        cv2.putText(annotated_frame, stats_text, (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
        cv2.putText(annotated_frame, stats_text, (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        
        return annotated_frame, helmet_count, no_helmet_count
    
    def detect_webcam(self, camera_id=0, save_output=False):
        """
        Run detection on webcam feed
        
        Args:
            camera_id: Camera device ID (default: 0)
            save_output: Whether to save the output video
        """
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            print(f"Error: Could not open camera {camera_id}")
            return
        
        # Get video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        
        # Setup video writer if saving
        writer = None
        if save_output:
            os.makedirs('outputs', exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f'outputs/webcam_detection_{timestamp}.mp4'
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            print(f"Saving output to: {output_path}")
        
        print("Starting webcam detection... Press 'q' to quit")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Error: Could not read frame")
                    break
                
                # Detect helmets in frame
                annotated_frame, helmet_count, no_helmet_count = self.detect_frame(frame)
                
                # Display frame
                cv2.imshow('Helmet Detection', annotated_frame)
                
                # Save frame if recording
                if writer:
                    writer.write(annotated_frame)
                
                # Exit on 'q' key
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
        finally:
            cap.release()
            if writer:
                writer.release()
            cv2.destroyAllWindows()
            print("\nWebcam detection stopped")
    
    def detect_video(self, video_path, save_output=True):
        """
        Run detection on video file
        
        Args:
            video_path: Path to input video file
            save_output: Whether to save the output video
        """
        if not os.path.exists(video_path):
            print(f"Error: Video file not found: {video_path}")
            return
        
        cap = cv2.VideoCapture(video_path)
        
        # Get video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Processing video: {video_path}")
        print(f"Resolution: {width}x{height}, FPS: {fps}, Total frames: {total_frames}")
        
        # Setup video writer
        writer = None
        if save_output:
            os.makedirs('outputs', exist_ok=True)
            video_name = os.path.splitext(os.path.basename(video_path))[0]
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f'outputs/{video_name}_detected_{timestamp}.mp4'
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            print(f"Saving output to: {output_path}")
        
        frame_count = 0
        total_helmet = 0
        total_no_helmet = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Detect helmets in frame
                annotated_frame, helmet_count, no_helmet_count = self.detect_frame(frame)
                total_helmet += helmet_count
                total_no_helmet += no_helmet_count
                
                # Display progress
                if frame_count % 30 == 0:
                    progress = (frame_count / total_frames) * 100
                    print(f"Progress: {progress:.1f}% (Frame {frame_count}/{total_frames})")
                
                # Display frame
                cv2.imshow('Helmet Detection', annotated_frame)
                
                # Save frame
                if writer:
                    writer.write(annotated_frame)
                
                # Exit on 'q' key
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\nDetection interrupted by user")
                    break
                    
        finally:
            cap.release()
            if writer:
                writer.release()
            cv2.destroyAllWindows()
            
            print(f"\nVideo processing completed!")
            print(f"Frames processed: {frame_count}")
            print(f"Total detections - With Helmet: {total_helmet}, Without Helmet: {total_no_helmet}")


def main():
    parser = argparse.ArgumentParser(description='Helmet Detection on Video/Webcam')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to trained model (e.g., runs/train/helmet_detection/weights/best.pt)')
    parser.add_argument('--source', type=str, default='0',
                        help='Video file path or camera ID (default: 0 for webcam)')
    parser.add_argument('--conf', type=float, default=0.5,
                        help='Confidence threshold (default: 0.5)')
    parser.add_argument('--save', action='store_true',
                        help='Save output video')
    
    args = parser.parse_args()
    
    # Check if model exists
    if not os.path.exists(args.model):
        print(f"Error: Model file not found: {args.model}")
        print("Please train the model first using train.py")
        return
    
    # Initialize detector
    detector = HelmetDetector(args.model, conf_threshold=args.conf)
    
    # Detect on webcam or video
    if args.source.isdigit():
        # Webcam
        camera_id = int(args.source)
        detector.detect_webcam(camera_id=camera_id, save_output=args.save)
    else:
        # Video file
        detector.detect_video(args.source, save_output=args.save)


if __name__ == '__main__':
    main()
