import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from model import PneumoniaDetector
import numpy as np

# Test the prediction method directly
def debug_prediction():
    print("Debugging prediction method...")
    
    # Load the model
    detector = PneumoniaDetector()
    detector.load_model()
    
    # Create a dummy input to test the prediction method
    dummy_input = np.random.rand(1, 224, 224, 3)  # Random image
    
    # Test prediction
    result = detector.predict_single_image(dummy_input[0])
    
    print(f"Prediction result: {result}")
    print(f"Prediction: {result['prediction']}")
    print(f"Confidence: {result['confidence']}")
    print(f"All probabilities: {result['all_probabilities']}")

if __name__ == "__main__":
    debug_prediction()
