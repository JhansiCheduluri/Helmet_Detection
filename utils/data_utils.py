"""
Utility functions for data preparation and validation
"""
import os
import shutil
from pathlib import Path
import yaml
from PIL import Image


def validate_dataset_structure():
    """
    Validate that the dataset follows YOLOv8 format
    """
    required_dirs = [
        'data/train/images',
        'data/train/labels',
        'data/valid/images',
        'data/valid/labels'
    ]
    
    print("Checking dataset structure...")
    all_exist = True
    
    for dir_path in required_dirs:
        if os.path.exists(dir_path):
            num_files = len(os.listdir(dir_path))
            print(f"✓ {dir_path} - {num_files} files")
        else:
            print(f"✗ {dir_path} - NOT FOUND")
            all_exist = False
    
    return all_exist


def count_dataset():
    """
    Count images and labels in dataset
    """
    splits = ['train', 'valid', 'test']
    
    print("\nDataset Summary:")
    print("-" * 50)
    
    for split in splits:
        img_dir = f'data/{split}/images'
        lbl_dir = f'data/{split}/labels'
        
        if os.path.exists(img_dir):
            images = [f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
            labels = [f for f in os.listdir(lbl_dir) if f.endswith('.txt')] if os.path.exists(lbl_dir) else []
            
            print(f"{split.upper():8s}: {len(images):4d} images, {len(labels):4d} labels")
            
            # Check for mismatches
            if len(images) != len(labels):
                print(f"  ⚠️  Warning: Mismatch between images and labels!")
        else:
            print(f"{split.upper():8s}: Directory not found")
    
    print("-" * 50)


def validate_labels(split='train', max_check=100):
    """
    Validate YOLO label format
    
    Args:
        split: Dataset split to check ('train', 'valid', 'test')
        max_check: Maximum number of labels to check
    """
    label_dir = f'data/{split}/labels'
    
    if not os.path.exists(label_dir):
        print(f"Label directory not found: {label_dir}")
        return
    
    label_files = [f for f in os.listdir(label_dir) if f.endswith('.txt')][:max_check]
    
    print(f"\nValidating {len(label_files)} labels in {split} set...")
    
    issues = []
    for label_file in label_files:
        label_path = os.path.join(label_dir, label_file)
        
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        for line_num, line in enumerate(lines, 1):
            parts = line.strip().split()
            
            if len(parts) != 5:
                issues.append(f"{label_file}:{line_num} - Expected 5 values, got {len(parts)}")
                continue
            
            try:
                cls, x, y, w, h = map(float, parts)
                
                # Check class ID
                if cls not in [0, 1, 2]:
                    issues.append(f"{label_file}:{line_num} - Invalid class ID: {cls}")
                
                # Check bounding box coordinates (should be 0-1)
                if not (0 <= x <= 1 and 0 <= y <= 1 and 0 <= w <= 1 and 0 <= h <= 1):
                    issues.append(f"{label_file}:{line_num} - Coordinates out of range")
                    
            except ValueError:
                issues.append(f"{label_file}:{line_num} - Invalid numeric values")
    
    if issues:
        print(f"\n⚠️  Found {len(issues)} issues:")
        for issue in issues[:10]:  # Show first 10
            print(f"  - {issue}")
        if len(issues) > 10:
            print(f"  ... and {len(issues) - 10} more")
    else:
        print("✓ All labels are valid!")


def split_dataset(source_images, source_labels, train_split=0.8, valid_split=0.1):
    """
    Split dataset into train/valid/test sets
    
    Args:
        source_images: Directory containing all images
        source_labels: Directory containing all labels
        train_split: Proportion for training (default 0.8)
        valid_split: Proportion for validation (default 0.1)
        Test split = 1 - train_split - valid_split
    """
    import random
    
    print("Splitting dataset...")
    
    # Get all image files
    images = [f for f in os.listdir(source_images) if f.endswith(('.jpg', '.jpeg', '.png'))]
    random.shuffle(images)
    
    total = len(images)
    train_count = int(total * train_split)
    valid_count = int(total * valid_split)
    
    splits = {
        'train': images[:train_count],
        'valid': images[train_count:train_count + valid_count],
        'test': images[train_count + valid_count:]
    }
    
    for split, files in splits.items():
        img_dest = f'data/{split}/images'
        lbl_dest = f'data/{split}/labels'
        
        os.makedirs(img_dest, exist_ok=True)
        os.makedirs(lbl_dest, exist_ok=True)
        
        for img_file in files:
            # Copy image
            shutil.copy(
                os.path.join(source_images, img_file),
                os.path.join(img_dest, img_file)
            )
            
            # Copy label
            label_file = os.path.splitext(img_file)[0] + '.txt'
            label_src = os.path.join(source_labels, label_file)
            if os.path.exists(label_src):
                shutil.copy(
                    label_src,
                    os.path.join(lbl_dest, label_file)
                )
        
        print(f"  {split}: {len(files)} images")
    
    print("Dataset split complete!")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Dataset utilities')
    parser.add_argument('--validate', action='store_true', help='Validate dataset structure')
    parser.add_argument('--count', action='store_true', help='Count dataset files')
    parser.add_argument('--check-labels', type=str, help='Check label format (train/valid/test)')
    
    args = parser.parse_args()
    
    if args.validate:
        validate_dataset_structure()
    
    if args.count:
        count_dataset()
    
    if args.check_labels:
        validate_labels(args.check_labels)
    
    if not any([args.validate, args.count, args.check_labels]):
        # Run all checks by default
        validate_dataset_structure()
        count_dataset()
        validate_labels('train', max_check=50)
