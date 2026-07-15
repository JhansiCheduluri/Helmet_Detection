"""
Image inference script for single images or batch processing
"""
import os
import argparse
from ultralytics import YOLO
from PIL import Image
import matplotlib.pyplot as plt
from pathlib import Path
import cv2
import numpy as np


def draw_custom_boxes(image, results, model):
    """
    Draw custom colored boxes with text labels
    
    Args:
        image: Input image (numpy array or PIL Image)
        results: YOLO detection results
        model: YOLO model object
        
    Returns:
        Annotated image with custom boxes
    """
    # Convert PIL to numpy if needed
    if isinstance(image, Image.Image):
        img = np.array(image)
    else:
        img = image.copy()
    
    # Convert RGB to BGR for OpenCV
    if len(img.shape) == 3 and img.shape[2] == 3:
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    else:
        img_bgr = img.copy()
    
    result = results[0]
    
    for box in result.boxes:
        # Get box coordinates
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        class_name = model.names[cls_id]
        
        # Determine color and text based on class
    if cls_id == 0:  # head (no helmet)
        color = (0, 0, 255)  # Red
        label_text = "Helmet Not Detected"
    elif cls_id == 1:  # helmet
        color = (0, 255, 0)  # Green
        label_text = "Helmet Detected"
            color = (255, 165, 0)  # Orange
            label_text = f"{class_name}"
        
        # Draw bounding box
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, 3)
        
        # Prepare label with confidence
        label = f"{label_text} {conf:.2f}"
        
        # Get text size for background
        (label_width, label_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )
        
        # Draw label background
        cv2.rectangle(
            img_bgr,
            (x1, y1 - label_height - 10),
            (x1 + label_width, y1),
            color,
            -1
        )
        
        # Draw label text
        cv2.putText(
            img_bgr,
            label,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )
    
    # Convert back to RGB
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return img_rgb


def detect_image(model_path, image_path, conf_threshold=0.5, save_output=True):
    """
    Run detection on a single image
    
    Args:
        model_path: Path to trained model
        image_path: Path to input image
        conf_threshold: Confidence threshold
        save_output: Whether to save the output image
    """
    # Load model
    model = YOLO(model_path)
    
    # Load image
    image = Image.open(image_path)
    
    # Run inference
    results = model(image_path, conf=conf_threshold)
    
    # Get custom annotated image
    result = results[0]
    annotated_img = draw_custom_boxes(image, results, model)
    
    # Display results
    print(f"\nDetections in {os.path.basename(image_path)}:")
    helmet_count = 0
    no_helmet_count = 0
    
    for box in result.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        class_name = model.names[cls_id]
        
        if cls_id == 0:
            no_helmet_count += 1
            print(f"  - Helmet Not Detected: {conf:.2f}")
        elif cls_id == 1:
            helmet_count += 1
            print(f"  - Helmet Detected: {conf:.2f}")
        else:
            print(f"  - {class_name}: {conf:.2f}")
    
    print(f"\nSummary: {helmet_count} with helmet, {no_helmet_count} without helmet")
    
    # Save output
    if save_output:
        os.makedirs('outputs', exist_ok=True)
        output_path = f"outputs/{Path(image_path).stem}_detected.jpg"
        Image.fromarray(annotated_img).save(output_path)
        print(f"Saved result to: {output_path}")
    
    return annotated_img


def detect_batch(model_path, input_dir, conf_threshold=0.5):
    """
    Run detection on all images in a directory
    
    Args:
        model_path: Path to trained model
        input_dir: Directory containing images
        conf_threshold: Confidence threshold
    """
    # Load model
    model = YOLO(model_path)
    
    # Get all images
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
    images = [f for f in os.listdir(input_dir) if f.lower().endswith(image_extensions)]
    
    if not images:
        print(f"No images found in {input_dir}")
        return
    
    print(f"Processing {len(images)} images...")
    
    os.makedirs('outputs/batch', exist_ok=True)
    
    total_helmet = 0
    total_no_helmet = 0
    
    for i, img_name in enumerate(images, 1):
        img_path = os.path.join(input_dir, img_name)
        
        # Load image
        image = Image.open(img_path)
        
        # Run inference
        results = model(img_path, conf=conf_threshold, verbose=False)
        
        # Get custom annotated image
        annotated_img = draw_custom_boxes(image, results, model)
        
        # Count detections
        result = results[0]
        for box in result.boxes:
            cls_id = int(box.cls[0])
            if cls_id == 0:
                total_helmet += 1
            elif cls_id == 1:
                total_no_helmet += 1
        
        # Save result
        output_path = f"outputs/batch/{Path(img_name).stem}_detected.jpg"
        Image.fromarray(annotated_img).save(output_path)
        
        # Print progress
        if i % 10 == 0 or i == len(images):
            print(f"  Processed {i}/{len(images)} images")
    
    print(f"\nBatch processing complete! Results saved in outputs/batch/")
    print(f"Total: {total_helmet} with helmet, {total_no_helmet} without helmet")


def main():
    parser = argparse.ArgumentParser(description='Image inference for helmet detection')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to trained model')
    parser.add_argument('--image', type=str,
                        help='Path to single image')
    parser.add_argument('--dir', type=str,
                        help='Directory containing images for batch processing')
    parser.add_argument('--conf', type=float, default=0.5,
                        help='Confidence threshold')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.model):
        print(f"Error: Model not found: {args.model}")
        return
    
    if args.image:
        if not os.path.exists(args.image):
            print(f"Error: Image not found: {args.image}")
            return
        detect_image(args.model, args.image, args.conf)
    
    elif args.dir:
        if not os.path.exists(args.dir):
            print(f"Error: Directory not found: {args.dir}")
            return
        detect_batch(args.model, args.dir, args.conf)
    
    else:
        print("Please specify either --image or --dir")


if __name__ == '__main__':
    main()
