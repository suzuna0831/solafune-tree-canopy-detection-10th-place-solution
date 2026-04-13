# 10th Place Solution | Tree Canopy Detection (Solafune)

You can see the original post on Discussion: [Discussion](https://solafune.com/competitions/26ff758c-7422-4cd1-bfe0-daecfc40db70?menu=discussion&tab=&topicId=2cc1bff7-1f9e-4749-813e-0b3edca25a00)

### Overview

The primary challenges in this competition were the significant variation in Ground Sample Distance (GSD) across images, ranging from 10cm to 80cm, and the high density of microscopic tree canopies.

To address these challenges, this solution relies on the following three core approaches:

1.  **Resolution-Aware Transform**: A preprocessing and inference technique that normalizes the physical scale based on the image's GSD.
2.  **YOLO26x-seg**: The adoption of the latest model known for its strength in small object detection and inference speed.
3.  **Weighted Mask Fusion (WMF)**: A highly accurate ensemble method using weighted mask fusion.

### Evaluation Strategy (Stratified 4-Fold CV)

Since the training dataset was extremely limited to 150 images, **4-Fold Cross Validation** was adopted to stabilize model evaluation.  
Instead of a simple random split, a **Stratified K-Fold** was implemented using a combined key (e.g.,`urban_area_40` ) of two crucial attributes for this task: `scene_type` and `cm_resolution`.

---

### Preprocessing (Resolution-Aware Transform)

To absorb the differences in resolution across images, a resizing process (Resolution-Aware Transform) that unifies the physical scale representation was defined and applied during the training data generation stage.

The original images (1024x1024) are resized to specific pixel dimensions based on their GSD, and then **cropped into tiles of 512x512** with an overlap width of 256px (stride 256px).

The target pixel sizes after resizing for each GSD are as follows:

| Original GSD | Resized Image Size (px) |
| --- | --- |
| 10 cm, 20 cm | 512x512 |
| 40 cm | 1024x1024, 512x512 |
| 60 cm | 1536x1536, 1024x1024, 512x512 |
| 80 cm | 2048x2048, 1024x1024, 512x512 |

> Note: original image size is 1024x1024

### Model and Training Configuration

#### Model Selection

**YOLO26x-seg** was adopted for its superior inference speed, which was critical for executing the extensive tile-based inference and full-spec TTA (Test-Time Augmentation) within a practical timeframe.

#### Training Configuration

To compensate for the small dataset of 150 images, aggressive Data Augmentation was used to improve generalization. Additionally, free rotation was actively incorporated to eliminate the dependency on "orientation" typical in aerial photography.

```
train:
 epochs: 300
 batch: 4
 imgsz: 512
 
 # Augmentation
 mosaic: 1.0
 mixup: 0.15
 copy_paste: 0.5
 degrees: 180.0
 flipud: 0.5
 fliplr: 0.5
 
 optimizer: auto
 cos_lr: true
```

## Inference and Ensemble Strategy

During inference, we generated tile sets of multiple resolution scales from a single image using the same **Resolution-Aware Transform** applied during training, and performed a thorough ensemble.

### 1. Multi-Scale Inference and TTA

Test-Time Augmentation (TTA) using **d4** was applied to all tiles resized to multiple scales according to the GSD.

### 2. Weighted Mask Fusion (WMF) and Fold Ensemble

Due to the 50% tile overlap, multi-scale processing, and d4 TTA, a single model outputs a massive number of predictions. Furthermore, to create the final submission file, the inference results from a total of 4 models trained on each of the 4 folds were merged.

When integrating these, we adopted class-wise **Weighted Mask Fusion (WMF)**.

-   **Settings**: `iou_threshold: 0.75`
-   **Effect**: Instead of discarding overlapping masks with NMS, integrating the probabilities output from the 4 models with weights allowed for more accurate extraction of dense tree canopy boundaries. Experimental results showed that WMF (`10.2260`) achieved the highest accuracy compared to Soft-NMS (`10.2212`).
