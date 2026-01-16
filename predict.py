import argparse
from ultralytics import YOLO
import cv2
import os

def predict_yolo(model_path, source, save_dir, conf):
    print(f"Loading model from {model_path}...")
    
    try:
        model = YOLO(model_path)
        
        print(f"Running inference on {source}...")
        results = model.predict(source, save=True, project=save_dir, name='predict', conf=conf)
        
        for result in results:
            print(f"Saved inference result to: {result.save_dir}")
            
    except Exception as e:
        print(f"An error occurred during prediction: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run YOLO26 inference on images/videos")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained model weights (.pt)")
    parser.add_argument("--source", type=str, required=True, help="Path to image or video file")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--project", type=str, default="runs/detect", help="Project directory to save results")
    
    args = parser.parse_args()
    
    predict_yolo(args.weights, args.source, args.project, args.conf)
