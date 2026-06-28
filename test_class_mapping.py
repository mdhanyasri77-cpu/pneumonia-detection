import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import DataLoader
from model import PneumoniaDetector
import numpy as np

# Test the class mapping
def test_class_mapping():
    print("Testing class mapping...")
    
    # Create data loader to check class indices
    data_loader = DataLoader()
    local_data_path = data_loader.detect_local_dataset()
    
    if local_data_path:
        print(f"Using local dataset: {local_data_path}")
        train_gen, val_gen, test_gen = data_loader.create_data_generators(local_data_path)
        
        print(f"Class indices: {train_gen.class_indices}")
        print(f"Classes: {train_gen.class_indices}")
        
        # Load the trained model
        detector = PneumoniaDetector()
        detector.load_model()
        
        # Test with a sample from each class
        for class_name, class_idx in train_gen.class_indices.items():
            print(f"\nTesting class: {class_name} (index {class_idx})")
            
            # Get a sample batch and find an image of this class
            for i in range(min(5, len(train_gen))):
                x_batch, y_batch = train_gen[i]
                # Find first image of this class
                for j in range(len(y_batch)):
                    if np.argmax(y_batch[j]) == class_idx:
                        test_image = x_batch[j:j+1]
                        result = detector.predict_single_image(test_image[0])
                        print(f"  Expected: {class_name}")
                        print(f"  Predicted: {result['prediction']}")
                        print(f"  All probabilities: {result['all_probabilities']}")
                        break
                break

if __name__ == "__main__":
    test_class_mapping()
