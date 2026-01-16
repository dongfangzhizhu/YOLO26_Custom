import argparse
from ultralytics import YOLO
import time
import os

def onnx_inference(model_path, source, save_dir, conf):
    print(f"Loading ONNX model from {model_path}...")
    
    try:
        # Load the ONNX model using Ultralytics YOLO class for easy inference
        # Note: Ultralytics handles ONNX inference seamlessly if onnxruntime is installed
        model = YOLO(model_path, task='detect') 
        
        print(f"Running inference on {source}...")
        
        # Measure pure inference time (approximate)
        start_time = time.time()
        results = model.predict(source, save=True, project=save_dir, name='onnx_predict', conf=conf)
        end_time = time.time()
        
        print(f"Inference completed in {end_time - start_time:.4f} seconds.")
        
        for result in results:
            print(f"Saved inference result to: {result.save_dir}")
            
    except Exception as e:
        print(f"An error occurred during ONNX inference: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run YOLO26 ONNX inference")
    parser.add_argument("--model", type=str, required=True, help="Path to ONNX model (.onnx)")
    parser.add_argument("--source", type=str, required=True, help="Path to image or video file")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--project", type=str, default="runs/detect", help="Project directory to save results")
    
    args = parser.parse_args()
    
    onnx_inference(args.model, args.source, args.project, args.conf)
