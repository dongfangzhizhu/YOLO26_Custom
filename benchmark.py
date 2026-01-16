import argparse
from ultralytics import YOLO

def run_benchmark(model_path, data, device):
    print(f"Loading model from {model_path}...")
    
    try:
        model = YOLO(model_path)
        
        print(f"Running benchmark on {device}...")
        # Benchmark
        model.benchmark(data=data, device=device, verbose=True)
        
    except Exception as e:
        print(f"An error occurred during benchmark: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark YOLO26 model performance")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained model weights (.pt)")
    parser.add_argument("--data", type=str, default="data.yaml", help="Path to data config file")
    parser.add_argument("--device", type=str, default="0", help="Device to run on")
    
    args = parser.parse_args()
    
    run_benchmark(args.weights, args.data, args.device)
