from ultralytics import YOLO
import cv2
import sys
import os

# Priority Logic Configuration
PRIORITY_RULES = {
    'pothole': {'high': 50000, 'medium': 10000}, # Area thresholds in pixels
    'garbage': {'high': 80000, 'medium': 20000},
    'pipe_leak': {'high': 0, 'medium': 0},      # Always High if detected
    'street_light': {'high': float('inf'), 'medium': float('inf')}, # Always Low/Maintenance
    'road_crack': {'high': 50000, 'medium': 10000}
}

CLASS_PRIORITY_DEFAULT = {
    'pothole': 'Moderate',
    'garbage': 'Moderate',
    'pipe_leak': 'High',
    'street_light': 'Low',
    'road_crack': 'Low'
}

def calculate_priority(class_name, box_area):
    if class_name not in PRIORITY_RULES:
        return "Unknown"
    
    thresholds = PRIORITY_RULES[class_name]
    
    if class_name == 'pipe_leak':
        return 'High'
    if class_name == 'street_light':
        return 'Low'

    if box_area > thresholds['high']:
        return 'High'
    elif box_area > thresholds['medium']:
        return 'Moderate'
    else:
        return 'Low'

def run_inference(image_path, model_path='yolov8n.pt'):
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        return

    # Load model
    try:
        model = YOLO(model_path)
    except Exception as e:
        print(f"Error loading model: {e}")
        # Fallback to default pretrained if custom model fails meant for demo
        print("Falling back to default 'yolov8n.pt'...")
        model = YOLO('yolov8n.pt')

    # Run inference
    results = model(image_path)
    
    # Process results
    for result in results:
        boxes = result.boxes
        for box in boxes:
            # Bounding box coordinates
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            # Confidence
            conf = float(box.conf[0])
            
            # Class Name
            cls_id = int(box.cls[0])
            if result.names:
                class_name = result.names[cls_id]
            else:
                class_name = str(cls_id)
            
            # Dimensions
            width = x2 - x1
            height = y2 - y1
            area = width * height
            
            # Priority
            priority = calculate_priority(class_name, area)
            
            print(f"Detected: {class_name} | Confidence: {conf:.2f}")
            print(f"  - Box: [{x1}, {y1}, {x2}, {y2}]")
            print(f"  - Size: {width}x{height} (Area: {area} px)")
            print(f"  - Priority: {priority}")
            print("-" * 30)

            # (Optional) Save annotated image
            result.save(filename='result.jpg')
            print("Annotated image saved as 'result.jpg'")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python inference.py <path_to_image> [path_to_model]")
    else:
        img_path = sys.argv[1]
        mod_path = sys.argv[2] if len(sys.argv) > 2 else 'yolov8n.pt'
        run_inference(img_path, mod_path)
