import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import cv2
from pathlib import Path

class LightweightFractureModel:
    def __init__(self, input_shape=(224, 224, 3), num_classes=2):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        
    def build_model(self):
        """Build a lightweight fracture detection model using MobileNetV2"""
        
        # Use MobileNetV2 as base for lightweight architecture
        base_model = keras.applications.MobileNetV2(
            input_shape=self.input_shape,
            include_top=False,
            weights='imagenet',
            alpha=0.75  # Reduced width multiplier for lighter model
        )
        
        # Freeze base model initially
        base_model.trainable = False
        
        # Add custom classification head
        inputs = keras.Input(shape=self.input_shape)
        
        # Preprocessing
        x = keras.applications.mobilenet_v2.preprocess_input(inputs)
        
        # Base model
        x = base_model(x, training=False)
        
        # Global average pooling
        x = layers.GlobalAveragePooling2D()(x)
        
        # Dropout for regularization
        x = layers.Dropout(0.2)(x)
        
        # Classification head
        predictions = layers.Dense(self.num_classes, activation='softmax', name='predictions')(x)
        
        self.model = keras.Model(inputs, predictions)
        
        # Compile model
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.0001),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        return self.model
    
    def build_multi_class_model(self):
        """Build model for multi-class fracture detection"""
        
        base_model = keras.applications.MobileNetV2(
            input_shape=self.input_shape,
            include_top=False,
            weights='imagenet',
            alpha=0.75
        )
        
        base_model.trainable = False
        
        inputs = keras.Input(shape=self.input_shape)
        x = keras.applications.mobilenet_v2.preprocess_input(inputs)
        x = base_model(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.2)(x)
        
        # Multiple outputs for different aspects
        fracture_detection = layers.Dense(2, activation='softmax', name='fracture_detection')(x)
        fracture_type = layers.Dense(6, activation='softmax', name='fracture_type')(x)  # 5 types + none
        severity = layers.Dense(4, activation='softmax', name='severity')(x)  # none, low, medium, high
        body_part = layers.Dense(6, activation='softmax', name='body_part')(x)  # 5 parts + unknown
        
        self.model = keras.Model(
            inputs=inputs,
            outputs=[fracture_detection, fracture_type, severity, body_part]
        )
        
        # Compile with multiple losses
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.0001),
            loss={
                'fracture_detection': 'categorical_crossentropy',
                'fracture_type': 'categorical_crossentropy',
                'severity': 'categorical_crossentropy',
                'body_part': 'categorical_crossentropy'
            },
            loss_weights={
                'fracture_detection': 1.0,
                'fracture_type': 0.8,
                'severity': 0.6,
                'body_part': 0.4
            },
            metrics=['accuracy']
        )
        
        return self.model
    
    def preprocess_image(self, image_path):
        """Preprocess image for model input"""
        if isinstance(image_path, str):
            image = cv2.imread(image_path)
        else:
            image = image_path
            
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
            
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize to model input size
        image = cv2.resize(image, self.input_shape[:2])
        
        # Normalize pixel values
        image = image.astype(np.float32) / 255.0
        
        # Add batch dimension
        image = np.expand_dims(image, axis=0)
        
        return image
    
    def predict(self, image_path):
        """Make prediction on single image"""
        if self.model is None:
            raise ValueError("Model not built yet. Call build_model() first.")
            
        processed_image = self.preprocess_image(image_path)
        prediction = self.model.predict(processed_image, verbose=0)
        
        return prediction
    
    def predict_with_confidence(self, image_path):
        """Make prediction with confidence scores"""
        prediction = self.predict(image_path)
        
        if isinstance(prediction, list):  # Multi-output model
            results = {}
            output_names = ['fracture_detection', 'fracture_type', 'severity', 'body_part']
            
            for i, (output_name, pred) in enumerate(zip(output_names, prediction)):
                confidence = float(np.max(pred))
                predicted_class = int(np.argmax(pred))
                results[output_name] = {
                    'predicted_class': predicted_class,
                    'confidence': confidence,
                    'probabilities': pred[0].tolist()
                }
            
            return results
        else:  # Single output model
            confidence = float(np.max(prediction))
            predicted_class = int(np.argmax(prediction))
            
            return {
                'predicted_class': predicted_class,
                'confidence': confidence,
                'probabilities': prediction[0].tolist()
            }
    
    def save_model(self, filepath):
        """Save the trained model"""
        if self.model is None:
            raise ValueError("No model to save")
            
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load a trained model"""
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")
        return self.model
    
    def convert_to_tflite(self, output_path):
        """Convert model to TensorFlow Lite for mobile deployment"""
        if self.model is None:
            raise ValueError("No model to convert")
            
        # Convert to TensorFlow Lite
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        
        # Optional: Use float16 quantization for even smaller size
        converter.target_spec.supported_types = [tf.float16]
        
        tflite_model = converter.convert()
        
        # Save the model
        with open(output_path, 'wb') as f:
            f.write(tflite_model)
            
        print(f"TensorFlow Lite model saved to {output_path}")
        print(f"Model size: {len(tflite_model) / 1024 / 1024:.2f} MB")
        
        return tflite_model
    
    def get_model_summary(self):
        """Get model architecture summary"""
        if self.model is None:
            raise ValueError("Model not built yet")
            
        self.model.summary()
        
        # Calculate total parameters
        total_params = self.model.count_params()
        print(f"\nTotal parameters: {total_params:,}")
        print(f"Estimated model size: {total_params * 4 / 1024 / 1024:.2f} MB")

def main():
    """Test the model architecture"""
    print("Building lightweight fracture detection model...")
    
    # Create model instance
    model = LightweightFractureModel()
    
    # Build simple binary classification model
    print("\n1. Building binary classification model...")
    model.build_model()
    model.get_model_summary()
    
    # Build multi-class model
    print("\n2. Building multi-class model...")
    model_multi = LightweightFractureModel()
    model_multi.build_multi_class_model()
    model_multi.get_model_summary()
    
    print("\nModel architecture created successfully!")
    print("Models are optimized for:")
    print("- Lightweight deployment")
    print("- Mobile and edge devices")
    print("- Fast inference")
    print("- Low memory usage")

if __name__ == "__main__":
    main()
