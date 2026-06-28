import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
import numpy as np
from config import Config

class DataLoader:
    def __init__(self):
        self.config = Config()
        self.img_size = self.config.IMG_SIZE
        self.batch_size = self.config.BATCH_SIZE
        
    def create_data_generators(self, data_dir):
        """Create train, validation, and test data generators"""
        
        # Check if this is the local dataset structure with opacity/viral/bacterial
        opacity_dir = os.path.join(data_dir, 'opacity')
        if os.path.exists(opacity_dir):
            # Handle local dataset structure: normal, opacity (mixed viral/bacterial)
            print("Detected local dataset structure with opacity images")
            
            # Create a temporary structure for 3-class training
            import shutil
            temp_data_dir = os.path.join(self.config.DATA_DIR, 'temp_multiclass')
            if os.path.exists(temp_data_dir):
                shutil.rmtree(temp_data_dir)
            
            os.makedirs(os.path.join(temp_data_dir, 'normal'), exist_ok=True)
            os.makedirs(os.path.join(temp_data_dir, 'viral'), exist_ok=True)
            os.makedirs(os.path.join(temp_data_dir, 'bacterial'), exist_ok=True)
            
            # Copy normal images (limit to match viral count)
            normal_src = os.path.join(data_dir, 'normal')
            normal_files = []
            if os.path.exists(normal_src):
                normal_files = [f for f in os.listdir(normal_src) if f.lower().endswith(('.jpeg', '.jpg', '.png'))]
                # Limit to 148 samples (same as viral count)
                normal_files = normal_files[:148]
                for img_file in normal_files:
                    shutil.copy2(os.path.join(normal_src, img_file), 
                               os.path.join(temp_data_dir, 'normal', img_file))
            
            # Separate viral and bacterial images from opacity folder
            viral_files = []
            bacterial_files = []
            if os.path.exists(opacity_dir):
                all_files = [f for f in os.listdir(opacity_dir) if f.lower().endswith(('.jpeg', '.jpg', '.png'))]
                
                for img_file in all_files:
                    if 'virus' in img_file.lower():
                        viral_files.append(img_file)
                    elif 'bacteria' in img_file.lower():
                        bacterial_files.append(img_file)
                
                # Limit viral files to 148 (all available)
                for img_file in viral_files:
                    shutil.copy2(os.path.join(opacity_dir, img_file), 
                               os.path.join(temp_data_dir, 'viral', img_file))
                
                # Limit bacterial files to 148 (same as viral count)
                bacterial_files = bacterial_files[:148]
                for img_file in bacterial_files:
                    shutil.copy2(os.path.join(opacity_dir, img_file), 
                               os.path.join(temp_data_dir, 'bacterial', img_file))
            
            # Use the multiclass directory for training
            training_dir = temp_data_dir
            normal_count = len(os.listdir(os.path.join(temp_data_dir, 'normal')))
            viral_count = len(os.listdir(os.path.join(temp_data_dir, 'viral')))
            bacterial_count = len(os.listdir(os.path.join(temp_data_dir, 'bacterial')))
            print(f"Created BALANCED multiclass dataset: {normal_count} normal, {viral_count} viral, {bacterial_count} bacterial images")
        else:
            # Use the directory as-is (for standard Kaggle structure)
            training_dir = data_dir
        
        # Data augmentation for training with enhanced parameters
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=30,  # Increased rotation
            width_shift_range=0.3,  # Increased shift
            height_shift_range=0.3,  # Increased shift
            shear_range=0.3,  # Increased shear
            zoom_range=0.3,  # Increased zoom
            horizontal_flip=True,
            vertical_flip=False,  # Don't flip vertically for X-rays
            brightness_range=[0.8, 1.2],  # Add brightness variation
            fill_mode='nearest',
            validation_split=0.3  # 30% for validation+test
        )
        
        # Only rescaling for validation and test
        val_test_datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=0.3
        )
        
        # Training generator
        train_generator = train_datagen.flow_from_directory(
            training_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='training',
            shuffle=True,
            classes=['normal', 'viral', 'bacterial']
        )
        
        # Validation generator
        val_generator = val_test_datagen.flow_from_directory(
            training_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='validation',
            shuffle=False,
            classes=['normal', 'viral', 'bacterial']
        )
        
        # Split validation into validation and test
        val_data, val_labels = [], []
        test_data, test_labels = [], []
        
        # Get all validation data
        for i in range(len(val_generator)):
            batch_x, batch_y = val_generator[i]
            val_data.extend(batch_x)
            val_labels.extend(batch_y)
        
        val_data = np.array(val_data)
        val_labels = np.array(val_labels)
        
        # Split into validation and test
        val_data, test_data, val_labels, test_labels = train_test_split(
            val_data, val_labels, 
            test_size=0.5, 
            random_state=42,
            stratify=val_labels
        )
        
        return train_generator, (val_data, val_labels), (test_data, test_labels)
    
    def detect_local_dataset(self):
        """Detect and return path to local dataset"""
        # Check for local dataset in project root
        local_dataset_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), '..', 'test')
        if os.path.exists(local_dataset_path):
            normal_dir = os.path.join(local_dataset_path, 'normal')
            opacity_dir = os.path.join(local_dataset_path, 'opacity')
            
            if os.path.exists(normal_dir) and os.path.exists(opacity_dir):
                print(f"Found local dataset at: {local_dataset_path}")
                
                # Count images in each category
                normal_count = len([f for f in os.listdir(normal_dir) if f.lower().endswith(('.jpeg', '.jpg', '.png'))])
                opacity_count = len([f for f in os.listdir(opacity_dir) if f.lower().endswith(('.jpeg', '.jpg', '.png'))])
                
                print(f"   - Normal images: {normal_count}")
                print(f"   - Opacity images (pneumonia): {opacity_count}")
                
                return local_dataset_path
        
        return None

    def download_kaggle_dataset(self, dataset_name="paultimothymooney/chest-xray-pneumonia"):
        """Download dataset from Kaggle"""
        try:
            import kaggle
            print(f"Downloading dataset: {dataset_name}")
            kaggle.api.dataset_download_files(dataset_name, path=self.config.DATA_DIR, unzip=True)
            print("Dataset downloaded successfully!")
            return True
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            print("Please ensure you have configured Kaggle API credentials")
            return False
