import os
import numpy as np
import pandas as pd
from pathlib import Path
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
from model import LightweightFractureModel
import cv2
from tqdm import tqdm
import json

class FractureModelTrainer:
    def __init__(self, data_dir="data", model_dir="models"):
        self.data_dir = Path(data_dir)
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        
        self.model = None
        self.history = None
        
    def create_sample_images(self):
        """Create sample X-ray-like images for demonstration"""
        print("Creating sample X-ray images...")
        
        # Create sample images for each category
        categories = ['fractured', 'normal']
        
        for category in categories:
            category_dir = self.data_dir / "images" / category
            category_dir.mkdir(parents=True, exist_ok=True)
            
            # Create 10 sample images per category
            for i in range(10):
                # Create a synthetic X-ray-like image
                img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
                
                # Add some structure to make it look more like an X-ray
                if category == 'fractured':
                    # Add fracture line
                    cv2.line(img, (50, 50), (200, 200), (255, 255, 255), 2)
                    # Add some noise around fracture
                    noise = np.random.normal(0, 30, (224, 224, 3))
                    img = np.clip(img + noise, 0, 255).astype(np.uint8)
                else:
                    # Normal bone structure
                    cv2.rectangle(img, (50, 50), (200, 200), (200, 200, 200), -1)
                    # Add bone-like structure
                    cv2.ellipse(img, (125, 125), (50, 100), 0, 0, 360, (150, 150, 150), -1)
                
                # Save image
                filename = f"{category}_{i+1:03d}.jpg"
                cv2.imwrite(str(category_dir / filename), img)
        
        print(f"Created sample images in {self.data_dir}/images/")
        
    def load_data(self):
        """Load and preprocess training data"""
        print("Loading training data...")
        
        # Check if sample images exist, if not create them
        if not (self.data_dir / "images").exists():
            self.create_sample_images()
        
        images = []
        labels = []
        
        # Load images from both categories
        for category in ['fractured', 'normal']:
            category_dir = self.data_dir / "images" / category
            
            if category_dir.exists():
                image_files = list(category_dir.glob("*.jpg"))
                
                for img_path in tqdm(image_files, desc=f"Loading {category} images"):
                    try:
                        # Load and preprocess image
                        img = cv2.imread(str(img_path))
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        img = cv2.resize(img, (224, 224))
                        img = img.astype(np.float32) / 255.0
                        
                        images.append(img)
                        labels.append(category)
                        
                    except Exception as e:
                        print(f"Error loading {img_path}: {e}")
        
        # Convert to numpy arrays
        X = np.array(images)
        y = np.array(labels)
        
        # Encode labels
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y)
        
        # Convert to categorical
        y_categorical = keras.utils.to_categorical(y_encoded, num_classes=2)
        
        print(f"Loaded {len(X)} images")
        print(f"Image shape: {X.shape}")
        print(f"Label distribution: {np.bincount(y_encoded)}")
        
        return X, y_categorical, label_encoder
    
    def train_model(self, epochs=20, batch_size=16):
        """Train the fracture detection model"""
        print("Starting model training...")
        
        # Load data
        X, y, label_encoder = self.load_data()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training samples: {len(X_train)}")
        print(f"Test samples: {len(X_test)}")
        
        # Create model
        self.model = LightweightFractureModel()
        model = self.model.build_model()
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-7
            ),
            keras.callbacks.ModelCheckpoint(
                filepath=str(self.model_dir / "best_model.h5"),
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        # Train model
        self.history = model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(X_test, y_test),
            callbacks=callbacks,
            verbose=1
        )
        
        # Save final model
        model.save(str(self.model_dir / "fracture_model.h5"))
        
        # Save label encoder
        import joblib
        joblib.dump(label_encoder, str(self.model_dir / "label_encoder.pkl"))
        
        # Evaluate model
        test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
        print(f"\nFinal Test Accuracy: {test_accuracy:.4f}")
        print(f"Final Test Loss: {test_loss:.4f}")
        
        # Save training history
        history_df = pd.DataFrame(self.history.history)
        history_df.to_csv(str(self.model_dir / "training_history.csv"), index=False)
        
        return model, self.history
    
    def plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            print("No training history available")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        
        # Loss
        axes[0, 1].plot(self.history.history['loss'], label='Training Loss')
        axes[0, 1].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        
        # Precision
        if 'precision' in self.history.history:
            axes[1, 0].plot(self.history.history['precision'], label='Training Precision')
            axes[1, 0].plot(self.history.history['val_precision'], label='Validation Precision')
            axes[1, 0].set_title('Model Precision')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Precision')
            axes[1, 0].legend()
        
        # Recall
        if 'recall' in self.history.history:
            axes[1, 1].plot(self.history.history['recall'], label='Training Recall')
            axes[1, 1].plot(self.history.history['val_recall'], label='Validation Recall')
            axes[1, 1].set_title('Model Recall')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Recall')
            axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig(str(self.model_dir / "training_history.png"))
        plt.show()
        
        print(f"Training plots saved to {self.model_dir}/training_history.png")
    
    def convert_to_lightweight(self):
        """Convert model to lightweight formats"""
        if self.model is None:
            print("No model to convert")
            return
        
        print("Converting to lightweight formats...")
        
        # Convert to TensorFlow Lite
        tflite_path = str(self.model_dir / "fracture_model.tflite")
        self.model.convert_to_tflite(tflite_path)
        
        # Save model configuration
        config = {
            "model_type": "fracture_detection",
            "input_shape": [224, 224, 3],
            "num_classes": 2,
            "classes": ["normal", "fractured"],
            "model_files": {
                "full_model": "fracture_model.h5",
                "tflite_model": "fracture_model.tflite",
                "label_encoder": "label_encoder.pkl"
            }
        }
        
        with open(str(self.model_dir / "model_config.json"), 'w') as f:
            json.dump(config, f, indent=2)
        
        print("Lightweight model conversion completed!")

def main():
    """Main training function"""
    print("Starting Fracture Detection Model Training...")
    
    # Create trainer
    trainer = FractureModelTrainer()
    
    # Train model
    model, history = trainer.train_model(epochs=10, batch_size=8)
    
    # Plot training history
    trainer.plot_training_history()
    
    # Convert to lightweight formats
    trainer.convert_to_lightweight()
    
    print("\nTraining completed successfully!")
    print("Model files saved in 'models/' directory")
    print("You can now use the trained model for predictions")

if __name__ == "__main__":
    main()
