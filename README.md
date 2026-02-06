# Civic Issue Detection System - ML Module

This project contains the machine learning code for detecting civic issues like potholes, garbage, and pipe leaks using YOLOv8.

## Project Structure

```
AI model/
├── src/
│   ├── data.yaml       # Dataset configuration
│   ├── train.py        # Training script
│   └── inference.py    # Inference script with priority logic
├── requirements.txt    # Project dependencies
└── README.md           # This file
```

## Setup

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Dataset Setup**:
    - Download your datasets (e.g., RDD2022 for potholes).
    - Organize images into `train` and `val` folders.
    - Update `src/data.yaml` with the absolute path to your dataset.

    *Alternatively, for testing purposes, you can generate a dummy dataset:*
    ```bash
    python src/setup_dummy_data.py
    ```

## Usage

### Training
To train the model on your custom dataset:
```bash
python src/train.py
```
This will download `yolov8n.pt` (if not present) and start training based on `src/data.yaml`.

### Inference
To run detection on an image:
```bash
python src/inference.py <path_to_image>
```
Example:
```bash
python src/inference.py test_image.jpg
```

## Priority Logic
The system automatically assigns priority based on:
- **Class**: Pipe leaks are always High priority.
- **Size**: Large potholes/garbage are High priority.
