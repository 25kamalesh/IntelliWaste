import tensorflow as tf
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import io
import os
import base64
import cv2
from ultralytics import YOLO

# Load your trained model once
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "waste_classifier.h5")

model = tf.keras.models.load_model(MODEL_PATH)

# Initialize YOLO model for GENERIC object detection
# Use pre-trained YOLOv8 to detect ANY objects, then classify with waste_classifier.h5
yolo_model = None
try:
    # Use pre-trained YOLO for generic object detection
    yolo_model = YOLO('yolov8n.pt')  # Use nano for speed
    print("✅ YOLO object detector loaded!")
    print("   → Detects generic objects, classifies with waste_classifier.h5")
    print("   → Output: Organic or Recyclable (2 classes)")
except Exception as e:
    print(f"⚠️ YOLO model loading error: {e}")
    yolo_model = None

# Define your class labels in order
CLASS_NAMES = ['Organic','Recyclable']

def preprocess_image(image_bytes):
    # Load image, convert to grayscale or RGB as per your model, resize, normalize
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img = img.resize((224, 224))  # adjust size to your model input
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # batch dimension
    return img_array

def classify_image(image_bytes):
    img_array = preprocess_image(image_bytes)
    predictions = model.predict(img_array)
    class_idx = np.argmax(predictions[0])
    confidence = float(predictions[0][class_idx])
    return CLASS_NAMES[class_idx], confidence

def detect_objects(image_bytes):
    """
    Two-stage detection:
    1. YOLO detects objects (generic detection)
    2. Filter for waste-relevant objects only
    3. Crop each object and classify with waste_classifier.h5
    4. Return Organic or Recyclable for each object
    """
    if yolo_model is None:
        print("⚠️ YOLO model not available")
        return []
    
    # Define waste-relevant YOLO classes (COCO dataset class IDs)
    WASTE_RELEVANT_CLASSES = {
        # Food items (Organic)
        46: 'banana', 47: 'apple', 48: 'sandwich', 49: 'orange', 
        50: 'broccoli', 51: 'carrot', 52: 'hot dog', 53: 'pizza', 
        54: 'donut', 55: 'cake',
        
        # Containers & bottles (likely waste)
        39: 'bottle', 40: 'wine glass', 41: 'cup', 42: 'fork', 
        43: 'knife', 44: 'spoon', 45: 'bowl', 75: 'vase',
        
        # Electronics (E-waste)
        63: 'laptop', 64: 'mouse', 65: 'remote', 66: 'keyboard', 
        67: 'cell phone', 72: 'tv', 73: 'book',
        
        # Other potential waste
        76: 'scissors', 77: 'teddy bear', 78: 'hair drier', 
        79: 'toothbrush', 24: 'backpack', 25: 'umbrella',
        26: 'handbag', 27: 'tie', 28: 'suitcase'
    }
    
    try:
        # Load original image
        img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        img_array = np.array(img)
        
        print(f"\n{'='*60}")
        print(f"📸 Processing image: {img.width}x{img.height}")
        print(f"{'='*60}")
        
        # Step 1: YOLO detects objects (any objects)
        print(f"🔍 Step 1: YOLO detecting objects...")
        results = yolo_model(img_array, conf=0.30, iou=0.45, verbose=False)
        
        result_objects = []
        
        # Step 2: For each detected object, filter and classify
        for result in results:
            boxes = result.boxes
            print(f"\n🎯 YOLO found {len(boxes)} objects")
            
            if len(boxes) == 0:
                print("⚠️ No objects detected by YOLO")
                print("   Try: Better lighting, clearer view, move closer")
                continue
            
            for idx, box in enumerate(boxes):
                # Get bounding box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence_yolo = float(box.conf[0])
                class_id = int(box.cls[0])
                
                # Convert to integers
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                width = x2 - x1
                height = y2 - y1
                
                # Get YOLO class name
                yolo_class_name = result.names[class_id]
                
                # Filter out unwanted classes (person/faces)
                EXCLUDED_CLASSES = ['person']
                if yolo_class_name.lower() in EXCLUDED_CLASSES:
                    continue
                
                print(f"\n  Object #{idx+1}:")
                print(f"    YOLO detected: {yolo_class_name} (class_id={class_id})")
                print(f"    YOLO confidence: {confidence_yolo:.2f}")
                print(f"    bbox: [{x1}, {y1}, {x2}, {y2}]")
                
                # **FILTER: Only process waste-relevant objects**
                if class_id not in WASTE_RELEVANT_CLASSES:
                    print(f"    ⏭️  SKIPPED: Not a waste object (ignoring furniture, vehicles, etc.)")
                    continue
                
                # Size filter
                img_area = img.width * img.height
                box_area = width * height
                
                if box_area < img_area * 0.01:
                    print(f"    ❌ REJECTED: Too small")
                    continue
                    
                if box_area > img_area * 0.95:
                    print(f"    ❌ REJECTED: Too large")
                    continue
                
                # Step 2: Crop detected object
                try:
                    cropped_img = img.crop((x1, y1, x2, y2))
                    
                    # Step 3: Classify cropped object with waste_classifier.h5
                    print(f"    🔬 Classifying with waste_classifier.h5...")
                    
                    # Resize to model input size (224x224)
                    cropped_resized = cropped_img.resize((224, 224))
                    cropped_array = np.array(cropped_resized) / 255.0
                    cropped_array = np.expand_dims(cropped_array, axis=0)
                    
                    # Get prediction from waste_classifier.h5
                    prediction = model.predict(cropped_array, verbose=0)
                    class_idx = np.argmax(prediction[0])
                    confidence_classifier = float(prediction[0][class_idx])
                    
                    # Get waste category (Organic or Recyclable)
                    waste_category = CLASS_NAMES[class_idx]  # 'Organic' or 'Recyclable'
                    
                    print(f"    ✅ Classification: {waste_category} ({confidence_classifier:.2%})")
                    
                    # Add to results
                    result_objects.append({
                        'x': x1,
                        'y': y1,
                        'width': width,
                        'height': height,
                        'label': waste_category,           # Organic or Recyclable
                        'category': waste_category,        # For color coding
                        'confidence': confidence_classifier,
                        'yolo_object': yolo_class_name     # What YOLO detected
                    })
                    
                    print(f"    📦 Added: {waste_category} (was {yolo_class_name})")
                    
                except Exception as e:
                    print(f"    ❌ Error classifying: {e}")
                    continue
        
        print(f"\n{'='*60}")
        print(f"📊 FINAL: {len(result_objects)} objects classified")
        print(f"{'='*60}\n")
        
        return result_objects[:10]
        
    except Exception as e:
        print(f"\n{'='*60}")
        print(f"❌ ERROR: {e}")
        print(f"{'='*60}")
        import traceback
        traceback.print_exc()
        return []