# YOLO26 Training and Deployment Project

This project provides a comprehensive set of scripts to train, validate, export, and run inference with YOLO26 models using the Ultralytics framework.

## Project Structure

- `data.yaml`: Dataset configuration file.
- `requirements.txt`: Python dependencies.
- `check_dataset.py`: Validates dataset integrity before training.
- `train.py`: Trains a YOLO26 model.
- `predict.py`: Runs inference using a trained PyTorch model.
- `export.py`: Exports a trained model to ONNX format.
- `benchmark.py`: Benchmarks model performance (mAP and Speed).
- `onnx_inference.py`: Runs inference using an exported ONNX model.

## Setup

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Prepare Dataset**:
    Ensure your `data.yaml` points to valid train and validation datasets.
    Run the data checker:
    ```bash
    python check_dataset.py data.yaml
    ```

## Dataset Format

### 1. `data.yaml`
The `data.yaml` file defines the dataset root directory, paths to training/validation images, and class names.
- `path`: Root directory of the dataset.
- `train`: Relative path to training images from `path`.
- `val`: Relative path to validation images from `path`.
- `names`: A dictionary mapping class indices to class names.

### 2. Label Files (`.txt`)
Each image has a corresponding `.txt` file in the `labels` directory with the same name. Each line in the file represents one object in YOLO format:
`<class_id> <x_center> <y_center> <width> <height>`
- `class_id`: Integer index of the class (as defined in `data.yaml`).
- `x_center`, `y_center`: Normalized coordinates of the bounding box center (0.0 to 1.0).
- `width`, `height`: Normalized width and height of the bounding box (0.0 to 1.0).

## Usage

### 1. Training

Train a YOLO26 model. You can specify the model size (n, s, m, l, x).

```bash
# Train YOLO26n for 100 epochs on GPU 0
python train.py --model n --epochs 100 --device 0

# Resume training
python train.py --model n --resume

# Train with early stopping (patience=6)
python train.py --model n --patience 6
```

**Arguments:**
- `--model`: Model size (`n`, `s`, `m`, `l`, `x`). Default: `n`.
- `--epochs`: Number of epochs. Default: `100`.
- `--data`: Path to data config. Default: `data.yaml`.
- `--device`: Device ID (e.g., `0`, `0,1`, `cpu`). Default: `0`.
- `--resume`: Resume from last checkpoint.
- `--patience`: Early stopping patience. Stops if **Train Loss improves** while **Val Fitness worsens** for N consecutive epochs. Default: `6`.

### 2. Prediction (Inference)

Run inference on images or videos using a trained checkpoint.

```bash
python predict.py --weights runs/detect/train/weights/best.pt --source path/to/image.jpg
```

### 3. Export to ONNX

Export the trained model to ONNX format for deployment.

```bash
python export.py --weights runs/detect/train/weights/best.pt --format onnx --dynamic
```

### 4. ONNX Inference

Run inference using the exported ONNX model to verify it works.

```bash
python onnx_inference.py --model runs/detect/train/weights/best.onnx --source path/to/image.jpg
```

### 5. Benchmark

Evaluate the model's speed and accuracy on the validation set.

```bash
python benchmark.py --weights runs/detect/train/weights/best.pt --device 0
```
