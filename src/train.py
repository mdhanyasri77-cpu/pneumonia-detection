import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from data_loader import DataLoader
from model import PneumoniaDetector
from report_generator import ReportGenerator
from config import Config

def main():
    """Main training pipeline"""
    
    print("PNEUMONIA DETECTION SYSTEM - TRAINING PIPELINE")
    print("=" * 50)
    
    # Initialize components
    config = Config()
    data_loader = DataLoader()
    detector = PneumoniaDetector()
    report_gen = ReportGenerator()
    
    # Create directories if they don't exist
    os.makedirs(config.DATA_DIR, exist_ok=True)
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    os.makedirs(config.REPORTS_DIR, exist_ok=True)
    
    # Step 1: Check for local dataset or download
    print("\nStep 1: Checking for Dataset...")
    
    # First try to detect local dataset
    local_data_path = data_loader.detect_local_dataset()
    
    if local_data_path:
        print("Using local dataset!")
        data_path = local_data_path
    else:
        print("Local dataset not found. Downloading from Kaggle...")
        if not data_loader.download_kaggle_dataset():
            print("Failed to download dataset. Please check your Kaggle API credentials.")
            print("You can also manually download the dataset and place it in the data directory.")
            return
        data_path = os.path.join(config.DATA_DIR, 'chest_xray', 'chest_xray', 'train')
    
    # Step 2: Load and prepare data
    print("\nStep 2: Preparing Data...")
    
    if not os.path.exists(data_path):
        print(f"Data directory not found: {data_path}")
        print("Please ensure the dataset is properly extracted.")
        return
    
    train_generator, val_data, test_data = data_loader.create_data_generators(data_path)
    print("Data prepared successfully!")
    print(f"   - Training samples: {len(train_generator)} batches")
    print(f"   - Validation samples: {len(val_data[0])}")
    print(f"   - Test samples: {len(test_data[0])}")
    
    # Step 3: Build and train model
    print("\nStep 3: Building and Training Model...")
    model = detector.build_model()
    print("Model built successfully!")
    print(model.summary())
    
    print("\nTraining model...")
    history = detector.train_model(train_generator, val_data[0], val_data[1])
    print("Model training completed!")
    
    # Step 4: Evaluate model
    print("\nStep 4: Evaluating Model Performance...")
    metrics = detector.evaluate_model(test_data[0], test_data[1])
    
    print("Model Performance Metrics:")
    print(f"   - Accuracy: {metrics['accuracy']:.4f} ({metrics['accuracy']:.2%})")
    print(f"   - Precision: {metrics['precision']:.4f} ({metrics['precision']:.2%})")
    print(f"   - Recall: {metrics['recall']:.4f} ({metrics['recall']:.2%})")
    
    # Step 5: Generate visualizations
    print("\nStep 5: Generating Visualizations...")
    detector.plot_training_history()
    detector.plot_confusion_matrix(metrics['confusion_matrix'])
    
    # Step 6: Save model
    print("\nStep 6: Saving Model...")
    detector.save_model()
    
    # Step 7: Generate performance report
    print("\nStep 7: Generating Performance Report...")
    report_path = report_gen.generate_summary_report(metrics)
    print(f"Performance report saved to: {report_path}")
    
    print("\nTRAINING PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 50)
    print("You can now run the Streamlit application:")
    print("   streamlit run app.py")
    
    return detector, metrics

if __name__ == "__main__":
    detector, metrics = main()
