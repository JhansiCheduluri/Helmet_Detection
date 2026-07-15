# Construction Helmet Detection

A YOLOv8-based deep learning project for detecting construction workers with and without safety helmets in images, videos, and live webcam feeds.

## Features

- 🎯 **Real-time Detection**: Detect helmets in live webcam feeds
- 🎥 **Video Processing**: Process recorded video files
- 🖼️ **Image Inference**: Detect helmets in single images or batch process multiple images
- 📊 **Custom Training**: Train on your own dataset
- ⚡ **Fast & Accurate**: Powered by YOLOv8
- 📈 **Performance Metrics**: Track training performance with built-in evaluation

## Project Structure

```
Helmet_Detection/
├── data/                      # Dataset directory
│   ├── train/
│   │   ├── images/           # Training images
│   │   └── labels/           # Training labels (YOLO format)
│   ├── valid/
│   │   ├── images/           # Validation images
│   │   └── labels/           # Validation labels
│   └── test/
│       ├── images/           # Test images (optional)
│       └── labels/           # Test labels (optional)
├── models/                    # Saved model checkpoints
├── outputs/                   # Detection output videos/images
├── runs/                      # Training runs (auto-generated)
├── utils/                     # Utility scripts
│   └── data_utils.py         # Dataset validation utilities
├── train.py                   # Training script
├── detect_video.py            # Video/webcam detection
├── detect_image.py            # Image detection
├── config.yaml                # Training configuration
├── data.yaml                  # Dataset configuration
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended for training)
- Webcam (for live detection)

### Setup

1. **Clone or navigate to the project directory**:
   ```bash
   cd Helmet_Detection
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Linux/Mac
   # or
   venv\Scripts\activate  # On Windows
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Dataset Preparation

### Dataset Format

This project uses **YOLO format** for annotations. Each image should have a corresponding `.txt` file with the same name.

**Label format** (one line per object):
```
<class_id> <x_center> <y_center> <width> <height>
```

Where:
- `class_id`: 0 (with_helmet) or 1 (without_helmet)
- `x_center, y_center, width, height`: Normalized coordinates (0-1)

### Organizing Your Dataset

1. **Place your images and labels**:
   ```
   data/train/images/    -> Training images
   data/train/labels/    -> Training labels
   data/valid/images/    -> Validation images
   data/valid/labels/    -> Validation labels
   data/test/images/     -> Test images (optional)
   data/test/labels/     -> Test labels (optional)
   ```

2. **Validate your dataset**:
   ```bash
   python utils/data_utils.py --validate --count --check-labels train
   ```

### Dataset Sources

If you don't have a dataset, consider these options:

- **Roboflow Universe**: Search for "hard hat detection" datasets
- **Kaggle**: Construction helmet detection datasets
- **Create your own**: Annotate images using tools like:
  - [LabelImg](https://github.com/tzutalin/labelImg)
  - [Roboflow](https://roboflow.com)
  - [CVAT](https://github.com/opencv/cvat)

## Configuration

Edit `config.yaml` to customize training parameters:

```yaml
model:
  size: 's'  # n, s, m, l, x (larger = more accurate but slower)

training:
  epochs: 100
  batch_size: 16  # Reduce if out of memory
  img_size: 640
  device: 0  # 0 for GPU, 'cpu' for CPU
```

Edit `data.yaml` to match your dataset structure and class names.

## Training

### Start Training

```bash
python train.py
```

The script will:
- Load the YOLOv8 model
- Train on your dataset
- Save the best model to `runs/train/helmet_detection/weights/best.pt`
- Generate training plots and metrics

### Training Tips

- **Out of memory?** Reduce `batch_size` in `config.yaml`
- **Training too slow?** Use a smaller model size (`n` or `s`)
- **Want better accuracy?** Use a larger model (`m`, `l`, or `x`) and train longer
- **Monitor training**: Check `runs/train/helmet_detection/` for plots

## Inference

### 1. Webcam Detection (Real-time)

```bash
python detect_video.py --model runs/train/helmet_detection/weights/best.pt --source 0
```

Options:
- `--source 0`: Use default webcam (change to 1, 2, etc. for other cameras)
- `--conf 0.5`: Confidence threshold (0-1)
- `--save`: Save output video

Press `q` to quit.

### 2. Video File Detection

```bash
python detect_video.py --model runs/train/helmet_detection/weights/best.pt --source path/to/video.mp4 --save
```

Output will be saved in `outputs/` directory.

### 3. Image Detection

**Single image**:
```bash
python detect_image.py --model runs/train/helmet_detection/weights/best.pt --image path/to/image.jpg
```

**Batch processing**:
```bash
python detect_image.py --model runs/train/helmet_detection/weights/best.pt --dir path/to/images/
```

Results will be saved in `outputs/` directory.

## Model Performance

After training, evaluate your model:

```bash
# Validation is automatically run after training
# Or manually validate:
from ultralytics import YOLO
model = YOLO('runs/train/helmet_detection/weights/best.pt')
metrics = model.val()
print(f"mAP50: {metrics.box.map50}")
print(f"mAP50-95: {metrics.box.map}")
```

## Customization

### Adding More Classes

1. Update `data.yaml`:
   ```yaml
   nc: 3
   names:
     0: with_helmet
     1: without_helmet
     2: no_person
   ```

2. Update `config.yaml` with the new number of classes

3. Ensure your labels use the correct class IDs

### Adjusting Detection Thresholds

Modify in `config.yaml`:
```yaml
detection:
  conf_threshold: 0.5  # Lower = more detections (more false positives)
  iou_threshold: 0.45  # NMS threshold
```

## Troubleshooting

### Common Issues

**1. Out of memory during training**
- Reduce `batch_size` in `config.yaml`
- Use a smaller model (`yolov8n.pt`)
- Reduce `img_size` to 416

**2. Low detection accuracy**
- Train for more epochs
- Use a larger model
- Collect more diverse training data
- Check label quality with `utils/data_utils.py`

**3. Webcam not working**
- Try different `--source` values (0, 1, 2)
- Check camera permissions
- Test with: `python -c "import cv2; print(cv2.VideoCapture(0).isOpened())"`

**4. Slow inference**
- Use a smaller model (`n` or `s`)
- Reduce image size
- Use GPU instead of CPU

## Examples

### Training Output
```
Epoch 1/100: 100%|████████| 150/150 [01:23<00:00,  2.14it/s]
      Class     Images  Instances      P      R  mAP50  mAP50-95
        all        500       1250   0.85   0.82   0.88      0.65
with_helmet        500        800   0.88   0.85   0.91      0.68
without_helmet     500        450   0.82   0.79   0.85      0.62
```

### Detection Output
```
Detections in construction_site.jpg:
  - with_helmet: 0.89
  - with_helmet: 0.92
  - without_helmet: 0.78

Saved result to: outputs/construction_site_detected.jpg
```

## Advanced Usage

### Export Model to Other Formats

```python
from ultralytics import YOLO

model = YOLO('runs/train/helmet_detection/weights/best.pt')

# Export to ONNX
model.export(format='onnx')

# Export to TensorFlow
model.export(format='tflite')
```

### Using the Model in Python

```python
from ultralytics import YOLO

# Load model
model = YOLO('runs/train/helmet_detection/weights/best.pt')

# Predict
results = model('image.jpg', conf=0.5)

# Process results
for r in results:
    boxes = r.boxes
    for box in boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        print(f"Class: {model.names[cls_id]}, Confidence: {conf:.2f}")
```

## Performance Optimization

### For Training:
- Use mixed precision: Automatically enabled in YOLOv8
- Use larger batch sizes with more GPU memory
- Use multiple GPUs: Set `device: '0,1'` in config.yaml

### For Inference:
- Use TensorRT for faster inference on NVIDIA GPUs
- Use smaller model variants (yolov8n, yolov8s)
- Process lower resolution images

## Contributing

Contributions are welcome! Feel free to:
- Add new features
- Improve documentation
- Report bugs
- Submit pull requests

## License

This project is open-source and available under the MIT License.

## Acknowledgments

- **YOLOv8** by Ultralytics
- **OpenCV** for video processing
- The open-source computer vision community

## Contact

For questions or issues, please open an issue on the project repository.

---

**Happy Detecting! 🎯⛑️**
