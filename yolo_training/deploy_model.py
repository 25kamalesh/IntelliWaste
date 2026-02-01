#!/usr/bin/env python3
"""
Deploy the fine-tuned YOLO model to Django application
Updates models.py to use the custom waste detection model
"""

import os
import shutil
from pathlib import Path

def deploy_model():
    """Deploy trained model to Django app"""
    
    print("=" * 70)
    print("🚀 DEPLOYING CUSTOM WASTE DETECTION MODEL")
    print("=" * 70)
    print()
    
    # Find trained model
    model_paths = [
        Path('waste_detector_best.pt'),
        Path('runs/train/waste_detector/weights/best.pt'),
    ]
    
    model_path = None
    for path in model_paths:
        if path.exists():
            model_path = path
            break
    
    if model_path is None:
        print("❌ Trained model not found!")
        print("   Please run training first: python train_yolo.py")
        return False
    
    print(f"✅ Found trained model: {model_path}")
    print()
    
    # Copy to project root
    dest_path = Path('../waste_detector_custom.pt')
    shutil.copy(model_path, dest_path)
    print(f"✅ Copied model to: {dest_path}")
    print()
    
    # Create updated models.py snippet
    print("=" * 70)
    print("📝 UPDATE MODELS.PY")
    print("=" * 70)
    print()
    print("Replace the YOLO initialization section in models.py with:")
    print()
    print("-" * 70)
    print('''
# Initialize YOLO model for object detection
# Using CUSTOM fine-tuned model for waste detection
yolo_model = None
try:
    custom_model_path = 'waste_detector_custom.pt'
    if os.path.exists(custom_model_path):
        yolo_model = YOLO(custom_model_path)
        print("✅ Custom YOLO waste detector loaded successfully!")
    else:
        # Fallback to pre-trained model
        yolo_model = YOLO('yolov8s.pt')
        print("⚠️  Using pre-trained YOLO (custom model not found)")
except Exception as e:
    print(f"⚠️ Could not load YOLO model: {e}")
    yolo_model = None

# Define custom waste classes
CUSTOM_WASTE_CLASSES = {
    # Organic waste (classes 0-7) → Orange boxes
    0: ('food_waste', 'Organic'),
    1: ('fruit_waste', 'Organic'),
    2: ('vegetable_waste', 'Organic'),
    3: ('meat_waste', 'Organic'),
    4: ('dairy_waste', 'Organic'),
    5: ('bread_waste', 'Organic'),
    6: ('cooked_food', 'Organic'),
    7: ('organic_matter', 'Organic'),
    
    # Recyclable waste (classes 8-15) → Green boxes
    8: ('plastic_bottle', 'Recyclable'),
    9: ('glass_bottle', 'Recyclable'),
    10: ('aluminum_can', 'Recyclable'),
    11: ('paper', 'Recyclable'),
    12: ('cardboard', 'Recyclable'),
    13: ('plastic_container', 'Recyclable'),
    14: ('metal_can', 'Recyclable'),
    15: ('plastic_bag', 'Recyclable'),
}
''')
    print("-" * 70)
    print()
    
    # Create backup of current models.py
    models_py = Path('../Waste_classifier/models.py')
    if models_py.exists():
        backup_path = Path('../Waste_classifier/models.py.backup')
        shutil.copy(models_py, backup_path)
        print(f"✅ Backup created: {backup_path}")
        print()
    
    print("=" * 70)
    print("📝 MANUAL STEPS REQUIRED:")
    print("=" * 70)
    print()
    print("1. Open: Waste_classifier/models.py")
    print()
    print("2. Replace WASTE_CLASSES dictionary (around line 56-110)")
    print("   with CUSTOM_WASTE_CLASSES shown above")
    print()
    print("3. Replace YOLO initialization (around line 17-25)")
    print("   with custom YOLO loading shown above")
    print()
    print("4. Update detect_objects() function to use:")
    print("   if class_id not in CUSTOM_WASTE_CLASSES:")
    print()
    print("5. Restart Django server:")
    print("   python manage.py runserver")
    print()
    print("=" * 70)
    print("✅ DEPLOYMENT PREPARATION COMPLETE!")
    print("=" * 70)
    
    return True

if __name__ == "__main__":
    script_dir = Path(__file__).parent
    os.chdir(script_dir)
    deploy_model()
