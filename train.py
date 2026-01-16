import argparse
from ultralytics import YOLO

def train_yolo(model_size, epochs, data, imgsz, device, resume, batch, patience):
    # Construct model name, e.g., yolo26n.pt
    model_name = f"yolo26{model_size}.pt"
    print(f"Initializing model: {model_name}")
    
    try:
        # Load model
        model = YOLO(model_name)
        
        # Define custom callback for overfitting early stopping
        class OverfittingEarlyStopping:
            def __init__(self, patience=6):
                self.patience = patience
                self.counter = 0
                self.last_epoch_train_loss = float('inf')
                self.last_epoch_val_fitness = 0.0
                
            def __call__(self, trainer):
                current_epoch = trainer.epoch + 1
                if hasattr(trainer, 'loss_items'):
                    current_train_loss = trainer.loss_items.sum().item() 
                else:
                    current_train_loss = 0.0
                
                current_val_fitness = trainer.fitness
                
                print(f"\n[Epoch {current_epoch}] Train Loss: {current_train_loss:.4f} | Val Fitness: {current_val_fitness:.4f}")
                
                train_improved = current_train_loss < self.last_epoch_train_loss
                val_worsened = current_val_fitness < self.last_epoch_val_fitness
                
                if train_improved and val_worsened:
                    self.counter += 1
                    print(f"Overfitting warning: Train improved but Val worsened. Counter: {self.counter}/{self.patience}")
                else:
                    self.counter = 0
                    
                self.last_epoch_train_loss = current_train_loss
                self.last_epoch_val_fitness = current_val_fitness
                
                if self.counter >= self.patience:
                    print(f"Early stopping triggered! Overfitting detected for {self.patience} epochs.")
                    trainer.stop = True

        early_stopper = OverfittingEarlyStopping(patience=patience)
        model.add_callback("on_fit_epoch_end", early_stopper)

        # Train
        print(f"Starting training for {epochs} epochs on {device}...")
        results = model.train(
            data=data,
            epochs=epochs,
            imgsz=imgsz,
            device=device,
            resume=resume,
            batch=batch,
            patience=0, 
            val=True
        )
        
        print(f"Training complete. Results saved to {results.save_dir}")
        print(f"Best model: {results.save_dir}/weights/best.pt")
        
    except Exception as e:
        print(f"An error occurred during training: {e}")
        import sys
        sys.exit(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLO26 model")
    parser.add_argument("--model", type=str, default="n", choices=["n", "s", "m", "l", "x"], help="Model size: n, s, m, l, x")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--data", type=str, default="data.yaml", help="Path to data config file")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--device", type=str, default="0", help="Device to run on, e.g., 0, 0,1, cpu")
    parser.add_argument("--resume", action="store_true", help="Resume training from last checkpoint")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--patience", type=int, default=6, help="Early stopping patience (epochs without improvement). Default: 6")
    
    args = parser.parse_args()
    
    train_yolo(
        model_size=args.model,
        epochs=args.epochs,
        data=args.data,
        imgsz=args.imgsz,
        device=args.device,
        resume=args.resume,
        batch=args.batch,
        patience=args.patience
    )
