#!/bin/bash

# Helmet Detection Project Setup Script

echo "==================================="
echo "Helmet Detection Setup"
echo "==================================="

# Check Python version
echo "Checking Python version..."
python3 --version

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install requirements
echo "Installing dependencies..."
pip install -r requirements.txt

echo ""
echo "==================================="
echo "Setup Complete!"
echo "==================================="
echo ""
echo "Next steps:"
echo "1. Activate the virtual environment:"
echo "   source venv/bin/activate"
echo ""
echo "2. Prepare your dataset in the data/ folder"
echo "   - Place images in data/train/images and data/valid/images"
echo "   - Place labels in data/train/labels and data/valid/labels"
echo ""
echo "3. Validate your dataset:"
echo "   python utils/data_utils.py --validate --count"
echo ""
echo "4. Start training:"
echo "   python train.py"
echo ""
echo "5. Run detection:"
echo "   python detect_video.py --model runs/train/helmet_detection/weights/best.pt --source 0"
echo ""
echo "See README.md for detailed instructions."
echo "==================================="
