# Medical Image Object Detection Model
> **Note:** This repository is currently being updated. Full source code, dataset preprocessing scripts, and model weights will be added shortly.

## Project Overview
A YOLOv5su-based object detection model trained and tested on medical image (abdominal CT scans) dataset to detect 14 classes of medical abnormalities.

## Performance Metrics
| Metric | Value |
|--------|-------|
| mAP50  | 0.324 |
| mAP50-95  | 0.164 |
| Precision  | 0.365 |
| Recall  | 0.371 |
| Classes  | 14 |
| Training Images  | 13,500 |
| Validation Images  | 1,500 |
| Epochs Completed  | 150 (early stopped at 110) |
| Training Time  | 8.59 hours |

### Per-Class Performance
| Class | Instances | mAP50 |
|--------|-------|-----|
| Aortic enlargement  | | 0.658 |
| Atelectasis  | |0.276 |
| Calcification  || 0.143 |
| Cardiomegaly  | 0.67 |
| Consolidation  | 0.291 |
| ILD  | 0.346 |
| Infiltration  | 0.276 |
| Lung Opacity | 0.295 |
| Nodule/Mass | 0.288 |
| Other lesion | 0.165 |
| Pleural effusion | 0.42 |
| Pleural thickening | 0.285 |
| Pneumothorax | 0.144 |
| Pulmonary fibrosis | 0.28 |
