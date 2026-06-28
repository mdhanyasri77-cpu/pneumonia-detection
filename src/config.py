import os

class Config:
    # Data paths
    DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
    MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
    REPORTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'reports')
    
    # Model parameters
    IMG_SIZE = (224, 224)
    BATCH_SIZE = 32
    EPOCHS = 30
    LEARNING_RATE = 0.0005
    
    # Dataset splits
    TRAIN_SPLIT = 0.7
    VAL_SPLIT = 0.15
    TEST_SPLIT = 0.15
    
    # Medical information
    PNEUMONIA_PRECAUTIONS = [
        "Get plenty of rest and sleep",
        "Drink lots of fluids to stay hydrated",
        "Take prescribed medications as directed",
        "Use a humidifier to ease breathing",
        "Avoid smoking and secondhand smoke",
        "Practice good hand hygiene",
        "Follow up with your healthcare provider"
    ]
    
    RECOMMENDED_DIETS = [
        "Warm soups and broths",
        "Fresh fruits rich in Vitamin C (oranges, kiwi, strawberries)",
        "Leafy green vegetables",
        "Lean proteins (chicken, fish, eggs)",
        "Whole grains",
        "Probiotic-rich foods (yogurt, kefir)",
        "Herbal teas with honey and ginger",
        "Plenty of water"
    ]
    
    DISCLAIMER = """
    ⚠️ **Medical Disclaimer**: This AI-powered pneumonia detection system is intended for 
    educational and informational purposes only. It is NOT a substitute for professional 
    medical advice, diagnosis, or treatment. Always seek the advice of qualified healthcare 
    providers for any medical concerns.
    """
