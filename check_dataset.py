import sys
import yaml
from pathlib import Path
from ultralytics.utils.checks import check_file
from ultralytics.data.utils import check_cls_dataset, check_det_dataset
import os

def check_dataset(data_config_path):
    print(f"Checking dataset config: {data_config_path}")
    
    try:
        # Load yaml
        with open(data_config_path, 'r') as f:
            data = yaml.safe_load(f)
            
        print(f"Dataset info:")
        print(f"  Path: {data.get('path', 'Not specified')}")
        print(f"  Train: {data.get('train')}")
        print(f"  Val: {data.get('val')}")
        print(f"  Number of classes: {data.get('nc')}")
        print(f"  Classes: {data.get('names')}")
        
        # Check paths
        path = Path(data.get('path', ''))
        train_path = path / data.get('train') if not Path(data.get('train')).is_absolute() else Path(data.get('train'))
        val_path = path / data.get('val') if not Path(data.get('val')).is_absolute() else Path(data.get('val'))
        
        if not train_path.exists():
            print(f"[Error] Train path does not exist: {train_path}")
        else:
            print(f"[OK] Train path found: {train_path}")
            # Count images
            files = list(train_path.rglob('*.jpg')) + list(train_path.rglob('*.png')) + list(train_path.rglob('*.jpeg'))
            print(f"  Found {len(files)} training images")

        if not val_path.exists():
            print(f"[Error] Val path does not exist: {val_path}")
        else:
            print(f"[OK] Val path found: {val_path}")
            files = list(val_path.rglob('*.jpg')) + list(val_path.rglob('*.png')) + list(val_path.rglob('*.jpeg'))
            print(f"  Found {len(files)} validation images")

        print("\nDataset check complete.")
        
    except Exception as e:
        print(f"[Error] Failed to check dataset: {e}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        data_yaml = sys.argv[1]
    else:
        data_yaml = "data.yaml"
        
    if not os.path.exists(data_yaml):
         print(f"Error: {data_yaml} not found.")
         sys.exit(1)
         
    check_dataset(data_yaml)
