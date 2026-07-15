"""
Quick example script to demonstrate model usage
"""
from ultralytics import YOLO
import cv2


def quick_test():
    """
    Quick test to verify YOLOv8 installation
    """
    print("Testing YOLOv8 installation...")
    
    # Load a pretrained model (will download on first run)
    model = YOLO('yolov8n.pt')
    
    print("✓ YOLOv8 is working correctly!")
    print("\nModel loaded successfully.")
    print(f"Model has {len(model.names)} classes")
    
    # Test with a sample image (if exists)
    test_images = ['test.jpg', 'sample.jpg', 'image.jpg']
    
    for img in test_images:
        try:
            results = model(img, verbose=False)
            print(f"\n✓ Successfully processed {img}")
            break
        except:
            continue
    
    print("\nSetup is complete! You can now:")
    print("1. Prepare your dataset")
    print("2. Run: python train.py")
    print("3. Run: python detect_video.py --model <model_path> --source 0")


if __name__ == '__main__':
    quick_test()
