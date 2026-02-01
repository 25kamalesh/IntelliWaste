#!/usr/bin/env python3
"""
Fine-tune YOLOv8 for Waste Detection
Optimized for organic vs recyclable waste classification with bounding boxes
"""

import os
import sys
from pathlib import Path
from ultralytics import YOLO
import torch

def check_gpu():
    """Check if GPU is available for faster training"""
    if torch.cuda.is_available():
        print(f"✅ GPU Available: {torch.cuda.get_device_name(0)}")
        print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        return True
    else:
        print("⚠️  No GPU detected - Training will use CPU (slower)")
        print("   Consider using Google Colab with GPU for faster training")
        return False

def train_waste_detection_model():
    """
    Fine-tune YOLOv8 on waste detection dataset
    """
    print("=" * 70)
    print("🚀 YOLO WASTE DETECTION - FINE-TUNING")
    print("=" * 70)
    print()
    
    # Check GPU
    has_gpu = check_gpu()
    print()
    
    # Configuration
    CONFIG = {
        'base_model': 'yolov8s.pt',  # Small model - good balance
        'data_yaml': 'dataset/data.yaml',  # Use Roboflow's data.yaml
        'epochs': 50,  # Increase to 100-150 for better results
        'imgsz': 640,  # Image size
        'batch': 16 if has_gpu else 8,  # Adjust based on GPU memory
        'device': 0 if has_gpu else 'cpu',
        'project': 'runs/train',
        'name': 'waste_detector',
        'patience': 10,  # Early stopping patience
        'save': True,
        'plots': True,
    }
    
    print("📋 Training Configuration:")
    print(f"   Base Model: {CONFIG['base_model']}")
    print(f"   Dataset: {CONFIG['data_yaml']}")
    print(f"   Epochs: {CONFIG['epochs']}")
    print(f"   Image Size: {CONFIG['imgsz']}x{CONFIG['imgsz']}")
    print(f"   Batch Size: {CONFIG['batch']}")
    print(f"   Device: {CONFIG['device']}")
    print()
    
    # Verify dataset exists
    if not Path('dataset/train').exists():
        print("❌ ERROR: Dataset not found!")
        print("   Please run: python download_dataset.py")
        print("   And download a waste detection dataset first.")
        sys.exit(1)
    
    # Check dataset structure
    train_images = list(Path('dataset/train/images').glob('*'))
    val_images = list(Path('dataset/valid/images').glob('*'))  # Roboflow uses 'valid' not 'val'
    
    if len(train_images) == 0 or len(val_images) == 0:
        print("❌ ERROR: Dataset is empty!")
        print(f"   Train images: {len(train_images)}")
        print(f"   Val images: {len(val_images)}")
        sys.exit(1)
    
    print(f"📊 Dataset Statistics:")
    print(f"   Training images: {len(train_images)}")
    print(f"   Validation images: {len(val_images)}")
    print()
    
    # Load pre-trained model
    print("📥 Loading base YOLOv8 model...")
    model = YOLO(CONFIG['base_model'])
    print("✅ Model loaded successfully!")
    print()
    
    # Start training
    print("=" * 70)
    print("🏋️  STARTING TRAINING...")
    print("=" * 70)
    print()
    print("⏱️  This may take 30 minutes to 2 hours depending on:")
    print("   - Dataset size")
    print("   - GPU availability")
    print("   - Number of epochs")
    print()
    print("💡 Tip: You can monitor progress in real-time")
    print("   Training plots will be saved in: runs/train/waste_detector/")
    print()
    
    try:
        # Train the model
        results = model.train(
            data=CONFIG['data_yaml'],
            epochs=CONFIG['epochs'],
            imgsz=CONFIG['imgsz'],
            batch=CONFIG['batch'],
            device=CONFIG['device'],
            project=CONFIG['project'],
            name=CONFIG['name'],
            patience=CONFIG['patience'],
            save=CONFIG['save'],
            plots=CONFIG['plots'],
            
            # Advanced hyperparameters for waste detection
            augment=True,  # Data augmentation
            lr0=0.01,  # Initial learning rate
            lrf=0.01,  # Final learning rate
            momentum=0.937,
            weight_decay=0.0005,
            warmup_epochs=3,
            warmup_momentum=0.8,
            box=7.5,  # Box loss weight
            cls=0.5,  # Classification loss weight
            dfl=1.5,  # Distribution focal loss weight
            
            # Mosaic and mixup augmentation
            mosaic=1.0,
            mixup=0.0,
        )
        
        print()
        print("=" * 70)
        print("🎉 TRAINING COMPLETED SUCCESSFULLY!")
        print("=" * 70)
        print()
        
        # Get best model path
        best_model_path = Path(CONFIG['project']) / CONFIG['name'] / 'weights' / 'best.pt'
        last_model_path = Path(CONFIG['project']) / CONFIG['name'] / 'weights' / 'last.pt'
        
        print(f"✅ Best model saved: {best_model_path}")
        print(f"✅ Last model saved: {last_model_path}")
        print()
        
        # Validate the model
        print("🔍 Running validation on best model...")
        metrics = model.val()
        
        print()
        print("📊 Validation Metrics:")
        print(f"   mAP50: {metrics.box.map50:.4f}")
        print(f"   mAP50-95: {metrics.box.map:.4f}")
        print(f"   Precision: {metrics.box.p:.4f}")
        print(f"   Recall: {metrics.box.r:.4f}")
        print()
        
        # Copy best model to project root
        import shutil
        dest_path = Path('../waste_detector_best.pt')
        shutil.copy(best_model_path, dest_path)
        print(f"✅ Copied best model to: {dest_path}")
        print()
        
        print("=" * 70)
        print("📝 NEXT STEPS:")
        print("=" * 70)
        print("1. Review training plots in: runs/train/waste_detector/")
        print("2. Test your model: python test_model.py")
        print("3. Deploy to Django: python deploy_model.py")
        print()
        print("🎯 To use this model in your app:")
        print(f"   Update models.py to load: {dest_path}")
        print("=" * 70)
        
    except KeyboardInterrupt:
        print("\n⚠️  Training interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    # Change to training directory
    script_dir = Path(__file__).parent
    os.chdir(script_dir)
    
    print()
    train_waste_detection_model()
