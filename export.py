import argparse
from ultralytics import YOLO

def export_model(model_path, format, imgsz, dynamic):
    print(f"Loading model from {model_path}...")
    
    try:
        model = YOLO(model_path)
        
        print(f"Exporting model to {format}...")
        # Export the model
        path = model.export(format=format, imgsz=imgsz, dynamic=dynamic)
        
        print(f"Export complete. Model saved to: {path}")
        
    except Exception as e:
        print(f"An error occurred during export: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export YOLO26 model to ONNX or other formats")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained model weights (.pt)")
    parser.add_argument("--format", type=str, default="onnx", help="Export format (onnx, engine, openvino, etc.)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--dynamic", action="store_true", help="Enable dynamic axes for ONNX")
    
    args = parser.parse_args()
    
    export_model(args.weights, args.format, args.imgsz, args.dynamic)
