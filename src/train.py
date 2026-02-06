from ultralytics import YOLO
import os

def train_model():
    # Load a model
    # yolov8n.pt is the nano model, good for quick testing and lightweight deployment
    model = YOLO('yolov8n.pt') 

    # Train the model
    # data: path to data.yaml
    # epochs: number of training epochs
    # imgsz: image size
    print("Starting training...")
    try:
        results = model.train(
            data=os.path.join(os.path.dirname(__file__), 'data.yaml'),
            epochs=3,
            imgsz=640,
            project='civic_issue_project',
            name='yolov8_civic_model'
        )
        print("Training completed.")
        print(f"Best model saved at: {results.save_dir}")
    except Exception as e:
        print(f"Error during training: {e}")
        print("Please ensure you have configured 'data.yaml' correctly and downloaded the dataset.")

if __name__ == '__main__':
    train_model()
