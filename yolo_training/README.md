# 🗑️ YOLO Fine-Tuning for Waste Detection

Complete guide to fine-tune YOLOv8 for custom waste detection with organic/recyclable classification.

## 📋 Overview

This directory contains everything needed to train a custom YOLO model specifically for waste detection, dramatically improving accuracy over the generic COCO model.

### Why Fine-Tune?

**Before (Generic YOLO):**
- ❌ Only 47 objects (banana, apple, bottle, fork)
- ❌ No plastic bags, paper, cardboard, cans
- ❌ Can't distinguish waste types
- ❌ Poor in real waste scenarios

**After (Custom YOLO):**
- ✅ 16 specific waste classes
- ✅ Direct organic/recyclable classification
- ✅ Trained on real waste images
- ✅ 2-3x better accuracy

## 🏗️ Project Structure

```
yolo_training/
├── waste.yaml              # Dataset configuration (16 waste classes)
├── download_dataset.py     # Dataset download helper
├── train_yolo.py          # Training script (main)
├── test_model.py          # Test trained model
├── deploy_model.py        # Deploy to Django
├── dataset/               # Your dataset goes here
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   └── val/
│       ├── images/
│       └── labels/
├── runs/                  # Training outputs
│   └── train/
│       └── waste_detector/
│           ├── weights/
│           │   ├── best.pt     # Best model
│           │   └── last.pt     # Last epoch
│           └── *.png          # Training plots
└── README.md             # This file
```

## 🚀 Quick Start (3 Steps)

### Step 1: Get Dataset

**Option A: Roboflow (Recommended - 10 minutes)**

1. Go to [Roboflow Universe](https://universe.roboflow.com/)
2. Search: "waste detection" or "garbage classification"
3. Choose a dataset with 1000+ images
4. Recommended datasets:
   - [Trash Detection](https://universe.roboflow.com/roboflow-100/trash-detection)
   - [Garbage Classification](https://universe.roboflow.com/garbage-classification/garbage-mzifl)
5. Click "Download" → Select **YOLOv8** format
6. Run the download code:

```bash
cd yolo_training
# Paste and run Roboflow download code
# It will download to dataset/
```

**Option B: Your Own Dataset**

Organize your images like this:

```
dataset/
├── train/
│   ├── images/          # Your training images
│   │   ├── img1.jpg
│   │   └── img2.jpg
│   └── labels/          # YOLO format labels
│       ├── img1.txt     # Format: <class> <x> <y> <w> <h>
│       └── img2.txt
└── val/
    ├── images/
    └── labels/
```

Label format (YOLO):
```
0 0.5 0.5 0.2 0.3        # food_waste at center
8 0.3 0.4 0.15 0.25      # plastic_bottle
```

Use [LabelImg](https://github.com/HumanSignal/labelImg) or [Roboflow](https://roboflow.com) for labeling.

### Step 2: Train the Model

```bash
cd yolo_training
python train_yolo.py
```

**Training will:**
- Take 30 minutes to 2 hours (depending on GPU)
- Train for 50 epochs (can adjust)
- Save best model to `runs/train/waste_detector/weights/best.pt`
- Generate training plots

**Monitor progress:**
- Watch console output for epoch metrics
- Check plots in `runs/train/waste_detector/`

### Step 3: Deploy to Django

```bash
python deploy_model.py
```

Then update `Waste_classifier/models.py` (see deployment section below).

## 📊 Training Configuration

Edit `train_yolo.py` to customize:

```python
CONFIG = {
    'base_model': 'yolov8s.pt',    # yolov8n.pt (faster) or yolov8m.pt (accurate)
    'epochs': 50,                   # Increase to 100-150 for better results
    'imgsz': 640,                   # 416 (faster) or 1280 (accurate)
    'batch': 16,                    # Lower if GPU memory error
    'patience': 10,                 # Early stopping
}
```

**Model sizes:**
- `yolov8n.pt` - Nano (fastest, 6MB)
- `yolov8s.pt` - Small (balanced, 20MB) ⭐ **Recommended**
- `yolov8m.pt` - Medium (accurate, 50MB)

## 🎯 Waste Classes (16 Total)

### Organic Waste (0-7) - Orange Boxes
```
0: food_waste         - Mixed food scraps
1: fruit_waste        - Fruits, peels
2: vegetable_waste    - Vegetables, plant matter
3: meat_waste         - Meat, bones
4: dairy_waste        - Dairy products
5: bread_waste        - Bread, baked goods
6: cooked_food        - Prepared meals
7: organic_matter     - Other compostable
```

### Recyclable Waste (8-15) - Green Boxes
```
8:  plastic_bottle    - PET bottles
9:  glass_bottle      - Glass containers
10: aluminum_can      - Aluminum cans
11: paper             - Paper, documents
12: cardboard         - Cardboard boxes
13: plastic_container - Plastic packaging
14: metal_can         - Metal cans
15: plastic_bag       - Plastic bags
```

## 🔧 Deployment to Django

After training, update `Waste_classifier/models.py`:

### 1. Copy trained model

```bash
cp runs/train/waste_detector/weights/best.pt ../waste_detector_custom.pt
```

### 2. Update YOLO initialization

Replace the YOLO loading section (around line 17):

```python
# Initialize YOLO model - Custom waste detector
yolo_model = None
try:
    custom_model_path = 'waste_detector_custom.pt'
    if os.path.exists(custom_model_path):
        yolo_model = YOLO(custom_model_path)
        print("✅ Custom YOLO waste detector loaded!")
    else:
        yolo_model = YOLO('yolov8s.pt')  # Fallback
        print("⚠️  Using pre-trained YOLO")
except Exception as e:
    print(f"⚠️ YOLO loading error: {e}")
```

### 3. Update waste classes

Replace `WASTE_CLASSES` dictionary (around line 56):

```python
WASTE_CLASSES = {
    # Organic (0-7)
    0: ('food_waste', 'Organic'),
    1: ('fruit_waste', 'Organic'),
    2: ('vegetable_waste', 'Organic'),
    3: ('meat_waste', 'Organic'),
    4: ('dairy_waste', 'Organic'),
    5: ('bread_waste', 'Organic'),
    6: ('cooked_food', 'Organic'),
    7: ('organic_matter', 'Organic'),
    
    # Recyclable (8-15)
    8: ('plastic_bottle', 'Recyclable'),
    9: ('glass_bottle', 'Recyclable'),
    10: ('aluminum_can', 'Recyclable'),
    11: ('paper', 'Recyclable'),
    12: ('cardboard', 'Recyclable'),
    13: ('plastic_container', 'Recyclable'),
    14: ('metal_can', 'Recyclable'),
    15: ('plastic_bag', 'Recyclable'),
}
```

### 4. Restart server

```bash
python manage.py runserver
```

## 🧪 Testing Your Model

Before deployment, test the model:

```bash
python test_model.py
```

This will:
- Load your trained model
- Test on validation images
- Save annotated results to `test_results/`
- Show organic/recyclable counts

## 📈 Improving Accuracy

### 1. More Data
- Aim for 1000+ images per class
- Include varied lighting, angles, backgrounds
- Mix clean and dirty items

### 2. Data Augmentation
Training script includes:
- Rotation, scaling, flipping
- Color jittering
- Mosaic augmentation

### 3. Longer Training
```python
'epochs': 100,  # Instead of 50
```

### 4. Larger Model
```python
'base_model': 'yolov8m.pt',  # Instead of yolov8s.pt
```

### 5. Hyperparameter Tuning
Adjust in `train_yolo.py`:
- Learning rate: `lr0`, `lrf`
- Loss weights: `box`, `cls`
- Confidence threshold: `conf` (in detect_objects)

## 🐛 Troubleshooting

### Dataset not found
```
❌ ERROR: Dataset not found!
```
**Solution:** Run `python download_dataset.py` and download dataset first.

### Out of memory (GPU)
```
CUDA out of memory
```
**Solution:** Reduce batch size in `train_yolo.py`:
```python
'batch': 8,  # Instead of 16
```

### Poor detection accuracy
- Check if dataset is properly labeled
- Increase training epochs
- Use larger model (yolov8m.pt)
- Add more training data

### Model not loading in Django
```
⚠️ Could not load YOLO model
```
**Solution:** 
- Verify `waste_detector_custom.pt` exists in project root
- Check file path in models.py
- Ensure ultralytics package is installed

## 📚 Additional Resources

- [YOLOv8 Documentation](https://docs.ultralytics.com/)
- [Roboflow Universe](https://universe.roboflow.com/)
- [LabelImg - Image Annotation Tool](https://github.com/HumanSignal/labelImg)
- [Training Best Practices](https://docs.ultralytics.com/modes/train/)

## 🎯 Expected Results

With 1000+ images and 50 epochs:

**Metrics:**
- mAP50: 0.75-0.85 (good)
- mAP50-95: 0.45-0.60 (good)
- Precision: 0.70-0.85
- Recall: 0.65-0.80

**Real-world:**
- 80-90% detection rate for common waste
- Clear distinction between organic/recyclable
- Fast inference (~30ms per image on GPU)

## 💡 Tips

1. **Start small:** Test with 100-200 images first
2. **Validate early:** Check predictions after 10 epochs
3. **Use Colab:** Free GPU for faster training
4. **Version control:** Keep best models backed up
5. **Monitor training:** Watch for overfitting (val loss increases)

## 🚀 Next Steps

1. **Collect more data** - Cover edge cases
2. **Add more classes** - Hazardous waste, e-waste
3. **Multi-stage classification** - Combine YOLO + custom classifier
4. **Deploy to edge devices** - Raspberry Pi, Jetson Nano
5. **Add tracking** - Track waste over time

---

**Happy Training! 🎉**

For questions or issues, check training logs in `runs/train/waste_detector/`
