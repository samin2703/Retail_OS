# Retail Shelf Intelligence — Model Optimization & Share of Shelf Analytics

## Problem Statement
The baseline retail shelf detection model has a recall of **67.6%**, meaning approximately **32% of products on the shelf are missed**. In a real store, this leads to incorrect stock counts, failed replenishment triggers, and unreliable shelf analytics.

**Goal:** Increase Recall without significantly damaging Precision.

## Dataset
- **Source:** Retail OS (Roboflow export, YOLO format)
- **Classes:** 76 SKUs (anonymized as q1, q4, q7, ... q299)
- **Splits:** Train / Valid / Test
- **Key Challenge:** Severe class imbalance — samples per SKU range from **6 to 393** (65x ratio). This long-tail distribution causes the model to underperform on rare SKUs, directly reducing recall.

## Approach

### Dataset Analysis
Class distribution analysis revealed that:
- Top 3 SKUs have 350+ samples each
- 12+ SKUs have fewer than 10 samples
- This imbalance causes the model to ignore minority classes, reducing overall recall

### Optimization Strategy

| Parameter | Baseline | Optimized |
|-----------|----------|-----------|
| Model | YOLOv8s | YOLOv8m |
| Image Size | 640 | 800 |
| Epochs | 50 | 80 |
| Confidence Threshold | 0.50 | 0.25 |

**Why these changes:**
- **YOLOv8m:** Larger backbone extracts richer features, improving detection of visually similar SKUs across 76 classes
- **imgsz=800:** Retail shelf products are small and dense — higher resolution preserves fine details that the model needs to distinguish SKUs
- **Lower confidence threshold (0.25):** In retail, a missed product (false negative) is costlier than a false detection. Lowering the threshold increases detection sensitivity, directly boosting recall
- **More epochs:** Rare SKUs need more training exposure to be learned

## Results

| Metric | Baseline (YOLOv8s) | Optimized (YOLOv8m) |
|--------|---------------------|---------------------|
| Precision | 0.694 | 0.667 |
| Recall | 0.612 | 0.720 |
| mAP@50 | 0.676 | 0.741 |
| mAP@50-95 | 0.456 | 0.505 |

- **Recall improved from 61.2% → 72.0%** (+10.8 percentage points)
- **Precision remained stable** (minor decrease from 0.694 → 0.667)
- **mAP@50 improved from 0.676 → 0.741** (+6.5 points)
- Trade-off is acceptable: we detect significantly more products with minimal false positive increase

## Share of Shelf Analytics

The entire test dataset is treated as a **single representative store shelf**.

Each detected product is counted by SKU class, and the **Percentage Share of Shelf** is calculated as:

Share(%) = (Detections of SKU / Total Detections) × 100


![Share of Shelf](results/share_of_shelf.png)

### Key Business Insights
- Top 5 SKUs dominate the majority of shelf space
- 40+ SKUs each occupy less than 2% of the shelf — classic long-tail retail distribution
- High-recall detection is critical for accurate share-of-shelf measurement, as missed detections would skew analytics toward dominant SKUs

## Business Impact
In retail environments, **high recall is more critical than high precision** because:
- Missed detections → incorrect stock counts → failed auto-replenishment
- Undetected out-of-stock → lost sales revenue
- Skewed share-of-shelf data → poor brand visibility analytics

By improving recall from 61.2% to 72.0%, the system provides significantly more reliable shelf intelligence.

## How to Reproduce

```bash
# Install dependencies
pip install ultralytics matplotlib pyyaml

# Train optimized model
yolo detect train data=dataset/data.yaml model=yolov8m.pt epochs=80 imgsz=800 batch=16 device=0

# Evaluate with tuned confidence
yolo detect val model=runs/detect/train/weights/best.pt data=dataset/data.yaml conf=0.25

# Generate predictions on test set
yolo detect predict model=runs/detect/train/weights/best.pt source=dataset/test/images save_txt=True conf=0.25

# Run share of shelf analytics
python share_of_shelf.py


## Project Structure:

retail-shelf-intelligence/
├── dataset/                  # Dataset
├── share_of_shelf.py         # Share of shelf calculation & visualization
├── results/
│   └── share_of_shelf.png    # Share of shelf bar chart
├── requirements.txt
├── .gitignore
└── README.md