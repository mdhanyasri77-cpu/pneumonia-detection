import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import numpy as np
import os
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score
import matplotlib.pyplot as plt
import seaborn as sns
from config import Config

class PneumoniaDetector:
    def __init__(self):
        self.config = Config()
        self.model = None
        self.history = None
        
    def build_model(self):
        """Build CNN model using transfer learning with MobileNetV2"""
        
        # Load MobileNetV2 with pre-trained weights
        base_model = MobileNetV2(
            weights='imagenet',
            include_top=False,
            input_shape=(224, 224, 3)
        )
        
        # Freeze the base model
        base_model.trainable = False
        
        # Add custom layers for 3-class classification
        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dense(128, activation='relu')(x)
        x = Dropout(0.5)(x)
        x = Dense(64, activation='relu')(x)
        x = Dropout(0.3)(x)
        predictions = Dense(3, activation='softmax')(x)  # 3 classes: Normal, Viral, Bacterial
        
        # Create the final model
        self.model = Model(inputs=base_model.input, outputs=predictions)
        
        # Compile the model for multi-class classification
        self.model.compile(
            optimizer=Adam(learning_rate=self.config.LEARNING_RATE),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return self.model
    
    def train_model(self, train_generator, val_data, val_labels):
        """Train the model"""
        
        # Calculate class weights for balanced training (inverse frequency weighting)
        # Adjust weights to correct viral bias
        class_weights = {0: 1.0, 1: 0.7, 2: 1.3}  # Penalize viral, favor bacterial
        
        # Callbacks
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-6),
            ModelCheckpoint(
                filepath=os.path.join(self.config.MODELS_DIR, 'best_model.h5'),
                monitor='val_accuracy',
                save_best_only=True,
                mode='max'
            )
        ]
        
        # Train the model
        self.history = self.model.fit(
            train_generator,
            epochs=self.config.EPOCHS,
            validation_data=(val_data, val_labels),
            callbacks=callbacks,
            class_weight=class_weights,  # Add class weights
            verbose=1
        )
        
        return self.history
    
    def evaluate_model(self, test_data, test_labels):
        """Evaluate model performance for multi-class classification"""
        
        # Make predictions
        y_pred_proba = self.model.predict(test_data)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        # Convert one-hot encoded test labels to class indices
        if len(test_labels.shape) > 1 and test_labels.shape[1] > 1:
            test_labels = np.argmax(test_labels, axis=1)
        
        # Calculate metrics for multi-class
        accuracy = accuracy_score(test_labels, y_pred)
        precision = precision_score(test_labels, y_pred, average='weighted', zero_division=0)
        recall = recall_score(test_labels, y_pred, average='weighted', zero_division=0)
        
        # Generate classification report
        class_names = ['Normal', 'Viral', 'Bacterial']
        report = classification_report(test_labels, y_pred, target_names=class_names, zero_division=0)
        
        # Generate confusion matrix
        cm = confusion_matrix(test_labels, y_pred)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'classification_report': report,
            'confusion_matrix': cm,
            'predictions': y_pred,
            'prediction_probabilities': y_pred_proba
        }
    
    def plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            print("No training history available")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot accuracy
        ax1.plot(self.history.history['accuracy'], label='Training Accuracy')
        ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        
        # Plot loss
        ax2.plot(self.history.history['loss'], label='Training Loss')
        ax2.plot(self.history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.config.MODELS_DIR, 'training_history.png'))
        plt.show()
    
    def plot_confusion_matrix(self, cm):
        """Plot confusion matrix"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Normal', 'Pneumonia'],
                   yticklabels=['Normal', 'Pneumonia'])
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.savefig(os.path.join(self.config.MODELS_DIR, 'confusion_matrix.png'))
        plt.show()
    
    def save_model(self, filepath=None):
        """Save the trained model"""
        if filepath is None:
            filepath = os.path.join(self.config.MODELS_DIR, 'pneumonia_detector.h5')
        
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath=None):
        """Load a trained model"""
        if filepath is None:
            filepath = os.path.join(self.config.MODELS_DIR, 'pneumonia_detector.h5')
        
        self.model = tf.keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")
        return self.model
    
    def predict_single_image(self, image):
        """Make prediction on a single image"""
        if self.model is None:
            raise ValueError("Model not loaded. Please train or load a model first.")
        
        # Preprocess image
        if len(image.shape) == 3:
            image = tf.image.resize(image, self.config.IMG_SIZE)
            image = image / 255.0
            image = np.expand_dims(image, axis=0)
        
        # Make prediction
        predictions = self.model.predict(image)[0]
        
        # Check if this is a binary or multi-class model
        if len(predictions) == 1:
            # Binary model (old model)
            prediction = predictions[0]
            predicted_class = 'Pneumonia' if prediction > 0.5 else 'Normal'
            confidence = float(prediction if prediction > 0.5 else 1 - prediction)
            
            return {
                'prediction': predicted_class,
                'confidence': confidence,
                'raw_probability': float(prediction),
                'all_probabilities': {
                    'Normal': float(1 - prediction),
                    'Pneumonia': float(prediction),
                    'Viral': 0.0,
                    'Bacterial': 0.0
                }
            }
        else:
            # Multi-class model (new model)
            predicted_class_idx = np.argmax(predictions)
            confidence = float(predictions[predicted_class_idx])
            
            # Map class index to class name
            class_names = ['Normal', 'Viral', 'Bacterial']
            predicted_class = class_names[predicted_class_idx]
            
            return {
                'prediction': predicted_class,
                'confidence': confidence,
                'raw_probability': float(predictions[predicted_class_idx]),
                'all_probabilities': {
                    'Normal': float(predictions[0]),
                    'Viral': float(predictions[1]),
                    'Bacterial': float(predictions[2])
                }
            }
