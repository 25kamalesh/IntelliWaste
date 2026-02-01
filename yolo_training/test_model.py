#!/usr/bin/env python3
"""
Test the fine-tuned YOLO waste detection model
"""

import os
from pathlib import Path
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
import random

def test_model():
    """Test the trained model on sample images"""
    
    print("=" * 70)
    print("🧪 TESTING WASTE DETECTION MODEL")
    print("=" * 70)
    print()
    
    # Find the best model
    model_paths = [
        Path('../waste_detector_best.pt'),
        Path('runs/train/waste_detector/weights/best.pt'),
    ]
    
    model_path = None
    for path in model_paths:
        if path.exists():
            model_path = path
            break
    
    if model_path is None:
        print("❌ Model not found!")
        print("   Please run training first: python train_yolo.py")
        return
    
    print(f"✅ Loading model: {model_path}")
    model = YOLO(model_path)
    print()
    
    # Get test images
    test_dirs = [
        Path('dataset/test/images'),
        Path('dataset/val/images'),
    ]
    
    test_images = []
    for test_dir in test_dirs:
        if test_dir.exists():
            test_images = list(test_dir.glob('*.jpg')) + list(test_dir.glob('*.png'))
            if test_images:
                break
    
    if not test_images:
        print("⚠️  No test images found!")
        print("   Place test images in: dataset/test/images/")
        return
    
    # Test on random images
    num_samples = min(5, len(test_images))
    sample_images = random.sample(test_images, num_samples)
    
    print(f"🖼️  Testing on {num_samples} sample images...")
    print()
    
    output_dir = Path('test_results')
    output_dir.mkdir(exist_ok=True)
    
    for idx, img_path in enumerate(sample_images, 1):
        print(f"Testing image {idx}/{num_samples}: {img_path.name}")
        
        # Run detection
        results = model(img_path, conf=0.25, verbose=False)
        
        # Count detections by category
        organic_count = 0
        recyclable_count = 0
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                class_id = int(box.cls[0])
                if class_id < 8:  # Organic (classes 0-7)
                    organic_count += 1
                else:  # Recyclable (classes 8-15)
                    recyclable_count += 1
        
        print(f"  ✅ Detected: {organic_count} organic, {recyclable_count} recyclable")
        
        # Save annotated image
        annotated = results[0].plot()
        output_path = output_dir / f"result_{img_path.name}"
        Image.fromarray(annotated).save(output_path)
        print(f"  💾 Saved: {output_path}")
        print()
    
    print("=" * 70)
    print("✅ TESTING COMPLETE!")
    print(f"   Results saved in: {output_dir}/")
    print("=" * 70)

if __name__ == "__main__":
    script_dir = Path(__file__).parent
    os.chdir(script_dir)
    test_model()
