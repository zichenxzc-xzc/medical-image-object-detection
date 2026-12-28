# Chest X-Ray Abnormality Detection with YOLOv5
Detects 14 kinds of thoracic abnormality on chest X-rays from the VinDr-CXR dataset, 
using a YOLOv5su model trained with Ultralytics.
Self-directed learning project completed during my internship at Huiying Medical Technology, summer 2026.

![Training curves](results/results.png)

## Overview
- **Task:** multi-class object detection (bounding boxes) on chest radiographs
- **Data:** VinDr-CXR, resized to 640x640; 15,000 annotated training images split 90/10 -> 13,500 train / 1,500 val
- **Model:** YOLOv5su (Ultralytics), SGD, lr0 = 0.005, batch 16, early stopping (patience 30)
- **Training time:** 8.6 h on a single GPU

## Results (best model, validation set)
| Metric | Value |
|--------|-------|
| mAP@50  | 0.324 |
| mAP@50-95  | 0.164 |
| Precision  | 0.365 |
| Recall  | 0.371 |
| Best epoch | 110 (early stopped at 140 / 150) |

### Per-Class mAP@50
| Class | mAP@50 | Class | mAP@50 |
|--------|-------|------|------|
| Aortic enlargement  | 0.658 | Lung Opacity | 0.295 |
| Atelectasis  |0.276 | Nodule/Mass | 0.288 |
| Calcification  | 0.143 | Other lesion | 0.165 |
| Cardiomegaly  | 0.670 | Pleural effusion | 0.420 |
| Consolidation  | 0.291 | Pleural thickening | 0.285 |
| ILD  | 0.346 | Pneumothorax | 0.144 |
| Infiltration  | 0.276 | Pulmonary fibrosis | 0.280 |

### Experiments
| Run | Model | Max epochs | lr0 | Best mAP@50-95 |
|---|---|---|---|---|
| exp-5 | YOLOv5su | 50 | 0.01 | 0.154|
| exp-6 | YOLOv5su | 150 | 0.005 | **0.157** (final eval 0.164) |
| exp-7 | YOLOv5mu | 200 | 0.003 | 0.158 |

**Takeaways:** large, high-contrast findings (cardiomegaly, aortic enlargement) are detected
well; small or rare findings (calcification, pneumothorax) are the main weakness. A larger
model (v5m) and heavier augmentation (mixup, copy-paste) gave almost no gain, which suggests
the bottleneck is class imbalance and label noise rather than model capacity.

## Demo
![Web demo detecting pleural effusion](results/demo.png)

*Gradio web demo (`src/object_detection_app.py`) running the trained model on an external
test X-ray. Not for clinical use.*
*Image: Vivek Pai, [Radiopaedia.org](https://radiopaedia.org/cases/pleural-effusion-7), CC BY-NC-SA 3.0.
Boxes and labels added by the model.*

## Repository structure
```
src/
  split_train_val.py       # 90/10 train/val split
  train.py                  # YOLOv5su training (exp-6 settings)
  train_yolov5m.py          # YOLOv5mu run with heavier augmentation (exp-7)
  object_detection_app.py    # Gradio web demo for inference
configs/vindr_yolo.yaml      # dataset config (14 classes)
results/                     # training curves, PR/F1 curves, confusion matrix, metrics CSV
```

## Usage
```bash
pip install -r requirements.txt
python src/split_train_val.py        # set DATA_DIR first
python src/train.py                  # set the dataset path in configs/vindr_yolo.yaml
python src/object_detection_app.py   # needs trained weights at weights/best.pt
```

## Not included in this repository
Dataset images, labels, model weights and prediction images are not included,
because the VinDr-CXR dataset is under a restricted license.

## Acknowledgements
- Dataset: Nguyen et al., "VinDr-CXR," *Scientific Data*, 2022
- Framework: Ultralytics YOLO
- Completed during my internship at Huiying Medical Technology (2026)

## Disclaimer
This is a personal learning project, not a clinical tool. The model has not been validated
for medical use and must not be used for diagnosis.
