"""
Training script for Helmet Detection using YOLOv8
"""
import os
from ultralytics import YOLO
import yaml
import argparse


def train_model(config_path='config.yaml'):
    """
    Train YOLOv8 model for helmet detection
    
    Args:
        config_path: Path to config file containing training parameters
    """
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize YOLO model
    model_size = config['model']['size']  # n, s, m, l, x
    model = YOLO(f'yolov8{model_size}.pt')  # Load pretrained model
    
    # Training parameters
    epochs = config['training']['epochs']
    batch_size = config['training']['batch_size']
    img_size = config['training']['img_size']
    device = config['training']['device']
    
    print(f"Starting training with YOLOv8{model_size}")
    print(f"Epochs: {epochs}, Batch size: {batch_size}, Image size: {img_size}")
    
    # Train the model
    results = model.train(
        data='data.yaml',
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        device=device,
        project='runs/train',
        name='helmet_detection',
        patience=50,
        save=True,
        plots=True,
        verbose=True
    )
    
    # Validate the model
    print("\nValidating model...")
    metrics = model.val()
    
    print(f"\nTraining completed!")
    print(f"Best model saved at: runs/train/helmet_detection/weights/best.pt")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    
    return model


def main():
    parser = argparse.ArgumentParser(description='Train helmet detection model')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='Path to config file')
    args = parser.parse_args()
    
    if not os.path.exists('data.yaml'):
        print("Error: data.yaml not found. Please create it first.")
        print("See README.md for instructions.")
        return
    
    train_model(args.config)


if __name__ == '__main__':
    main()
