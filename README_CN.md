# YOLO26 训练与部署项目

本项目提供了一套完整的脚本，用于使用 Ultralytics 框架训练、验证、导出 YOLO26 模型并进行推理。

## 项目结构

- `data.yaml`: 数据集配置文件。
- `requirements.txt`: Python 依赖项。
- `check_dataset.py`: 在训练前验证数据集的完整性。
- `train.py`: 训练 YOLO26 模型。
- `predict.py`: 使用训练好的 PyTorch 模型进行推理。
- `export.py`: 将训练好的模型导出为 ONNX 格式。
- `benchmark.py`: 评估模型性能（mAP 和速度）。
- `onnx_inference.py`: 使用导出的 ONNX 模型进行推理。

## 环境搭建

1.  **安装依赖**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **准备数据集**:
    确保你的 `data.yaml` 指向有效的训练和验证数据集。
    运行数据检查器：
    ```bash
    python check_dataset.py data.yaml
    ```

## 数据格式说明

### 1. `data.yaml`
`data.yaml` 文件定义了数据集的根目录、训练/验证集图片的路径以及类别名称。
- `path`: 数据集的根目录。
- `train`: 相对于 `path` 的训练集图片路径。
- `val`: 相对于 `path` 的验证集图片路径。
- `names`: 类别索引到类别名称的映射字典。

### 2. 标签文件 (`.txt`)
每张图片在 `labels` 目录下都有一个同名的 `.txt` 文件。文件中的每一行代表一个目标，采用 YOLO 格式：
`<class_id> <x_center> <y_center> <width> <height>`
- `class_id`: 类别索引（在 `data.yaml` 中定义）。
- `x_center`, `y_center`: 目标框中心点的归一化坐标（0.0 到 1.0）。
- `width`, `height`: 目标框的归一化宽度和高度（0.0 到 1.0）。

## 使用方法

### 1. 训练

训练 YOLO26 模型。可以指定模型大小（n, s, m, l, x）。

```bash
# 在 GPU 0 上训练 YOLO26n 100 个 epoch
python train.py --model n --epochs 100 --device 0

# 恢复训练
python train.py --model n --resume

# 使用早停机制训练 (patience=6)
python train.py --model n --patience 6
```

**参数说明:**
- `--model`: 模型大小 (`n`, `s`, `m`, `l`, `x`)。默认值: `n`。
- `--epochs`: 训练次数。默认值: `100`。
- `--data`: 数据配置文件路径。默认值: `data.yaml`。
- `--device`: 设备 ID (例如 `0`, `0,1`, `cpu`)。默认值: `0`。
- `--resume`: 从上一个检查点恢复训练。
- `--patience`: 早停耐心值。如果 **训练损失改善** 但 **验证集指标变差** 持续 N 个 epoch，则停止。默认值: `6`。

### 2. 预测 (推理)

使用训练好的权重对图像或视频运行推理。

```bash
python predict.py --weights runs/detect/train/weights/best.pt --source path/to/image.jpg
```

### 3. 导出为 ONNX

将训练好的模型导出为 ONNX 格式以便部署。

```bash
python export.py --weights runs/detect/train/weights/best.pt --format onnx --dynamic
```

### 4. ONNX 推理

使用导出的 ONNX 模型运行推理以验证是否正常工作。

```bash
python onnx_inference.py --model runs/detect/train/weights/best.onnx --source path/to/image.jpg
```

### 5. 基准测试 (Benchmark)

在验证集上评估模型的速度和准确性。

```bash
python benchmark.py --weights runs/detect/train/weights/best.pt --device 0
```
