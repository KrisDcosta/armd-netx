import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50, DenseNet121, EfficientNetB0, MobileNetV3Large
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Conv2D, MaxPooling2D, Flatten, BatchNormalization, Input
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import cv2

# 1. Set seeds for reproducibility
def set_seeds(seed=42):
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['TF_DETERMINISTIC_OPS'] = '1'

set_seeds()

# 2. Data loading and EDA
def load_data(data_dir):
    """
    Load images and create dataframe with paths and labels
    """
    normal_dir = os.path.join(data_dir, 'normal')
    armd_dir = os.path.join(data_dir, 'armd')
    
    normal_files = [os.path.join(normal_dir, f) for f in os.listdir(normal_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
    armd_files = [os.path.join(armd_dir, f) for f in os.listdir(armd_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
    
    # Create dataframe
    data = pd.DataFrame({
        'image_path': normal_files + armd_files,
        'class': ['normal'] * len(normal_files) + ['armd'] * len(armd_files)
    })
    
    # Print class distribution
    print(f"Total images: {len(data)}")
    print(data['class'].value_counts())
    
    return data

# 3. Visualization functions
def visualize_samples(dataframe, num_samples=5):
    """
    Visualize random samples from each class
    """
    fig, axes = plt.subplots(2, num_samples, figsize=(15, 6))
    
    for i, class_name in enumerate(['normal', 'armd']):
        class_samples = dataframe[dataframe['class'] == class_name].sample(num_samples)
        
        for j, (_, row) in enumerate(class_samples.iterrows()):
            img = cv2.imread(row['image_path'])
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            axes[i, j].imshow(img)
            axes[i, j].set_title(class_name)
            axes[i, j].axis('off')
    
    plt.tight_layout()
    plt.show()

# 4. Preprocessing functions
def preprocess_image(image_path, target_size=(256, 256), crop_size=(224, 224), 
                    apply_clahe=True, apply_bilateral=True):
    """
    Preprocess a single image with bilateral filtering and center cropping
    """
    # Read image
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Apply bilateral filter for edge-preserving smoothing
    if apply_bilateral:
        img = cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)
    
    # Apply CLAHE for contrast enhancement
    if apply_clahe:
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        img = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)
    
    # Resize to target size
    img_resized = cv2.resize(img, target_size)
    
    # Center crop to crop_size
    h, w = target_size
    crop_h, crop_w = crop_size
    
    # Calculate crop coordinates
    start_x = (w - crop_w) // 2
    start_y = (h - crop_h) // 2
    
    # Perform center crop
    img_cropped = img_resized[start_y:start_y+crop_h, start_x:start_x+crop_w]
    
    # Normalize
    img_normalized = img_cropped / 255.0
    
    return img_normalized

def visualize_preprocessing(image_paths, n_samples=5):
    """
    Visualize original and preprocessed versions of random images
    """
    # Select random samples if more paths than requested samples
    if len(image_paths) > n_samples:
        selected_paths = np.random.choice(image_paths, n_samples, replace=False)
    else:
        selected_paths = image_paths
        
    fig, axes = plt.subplots(len(selected_paths), 4, figsize=(16, 4*len(selected_paths)))
    
    # If only one sample, wrap axes in a list to make it 2D
    if len(selected_paths) == 1:
        axes = [axes]
    
    for i, path in enumerate(selected_paths):
        # Original image
        original = cv2.imread(path)
        original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
        
        # Bilateral filter only
        bilateral = cv2.bilateralFilter(original, d=9, sigmaColor=75, sigmaSpace=75)
        
        # CLAHE only
        lab = cv2.cvtColor(original, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        clahe_img = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)
        
        # Full preprocessing
        preprocessed = preprocess_image(path)
        
        # Display images
        axes[i, 0].imshow(original)
        axes[i, 0].set_title('Original')
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(bilateral)
        axes[i, 1].set_title('Bilateral Filter')
        axes[i, 1].axis('off')
        
        axes[i, 2].imshow(clahe_img)
        axes[i, 2].set_title('CLAHE')
        axes[i, 2].axis('off')
        
        axes[i, 3].imshow(preprocessed)
        axes[i, 3].set_title('Full Preprocessing')
        axes[i, 3].axis('off')
    
    plt.tight_layout()
    plt.show()

# Function to run preprocessing visualization on random samples
def run_preprocessing_visualization(data_df, num_samples=5):
    """
    Run preprocessing visualization on random samples from the dataset
    """
    # Sample images from each class
    normal_samples = data_df[data_df['class'] == 'normal'].sample(num_samples//2 + num_samples%2)['image_path'].tolist()
    armd_samples = data_df[data_df['class'] == 'armd'].sample(num_samples//2)['image_path'].tolist()
    
    # Combine samples
    all_samples = normal_samples + armd_samples
    
    print(f"Visualizing preprocessing steps for {len(all_samples)} images...")
    visualize_preprocessing(all_samples, len(all_samples))
    
    return

# 5. Data generators with on-the-fly preprocessing
def create_data_generators(train_df, val_df, test_df, batch_size=16, target_size=(256, 256), crop_size=(224, 224)):
    """
    Create data generators with on-the-fly preprocessing and augmentation
    """
    # Custom preprocessing function for the generators
    def preprocess_func(img):
        # Apply bilateral filter
        img = cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)
        
        # Apply CLAHE
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        img = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)
        
        # Don't need to crop here as we'll set the target size to crop_size in the generator
        return img
    
    # Training generator with augmentation
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_func,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=[0.9, 1.1],
        fill_mode='constant',
        rescale=1./255
    )
    
    # Validation and test generators with only preprocessing
    test_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_func,
        rescale=1./255
    )
    
    train_generator = train_datagen.flow_from_dataframe(
        dataframe=train_df,
        x_col='image_path',
        y_col='class',
        target_size=crop_size,  # Directly use crop_size as target
        batch_size=batch_size,
        class_mode='binary',
        shuffle=True
    )
    
    val_generator = test_datagen.flow_from_dataframe(
        dataframe=val_df,
        x_col='image_path',
        y_col='class',
        target_size=crop_size,
        batch_size=batch_size,
        class_mode='binary',
        shuffle=False
    )
    
    test_generator = test_datagen.flow_from_dataframe(
        dataframe=test_df,
        x_col='image_path',
        y_col='class',
        target_size=crop_size,
        batch_size=batch_size,
        class_mode='binary',
        shuffle=False
    )
    
    return train_generator, val_generator, test_generator

# 6. Model building functions
def build_model(base_model_name, input_shape=(224, 224, 3), trainable=False):
    """
    Build a transfer learning model
    """
    if base_model_name == 'ResNet50':
        base_model = ResNet50(weights='imagenet', include_top=False, input_shape=input_shape)
        last_conv_layer = 'conv5_block3_out'
    elif base_model_name == 'DenseNet121':
        base_model = DenseNet121(weights='imagenet', include_top=False, input_shape=input_shape)
        last_conv_layer = 'conv5_block16_concat'
    elif base_model_name == 'EfficientNetB0':
        base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=input_shape)
        last_conv_layer = 'top_activation'
    elif base_model_name == 'MobileNetV3Large':
        base_model = MobileNetV3Large(weights='imagenet', include_top=False, input_shape=input_shape)
        last_conv_layer = 'expanded_conv_10/add'
    elif base_model_name == 'CustomCNN':
        # Build a custom 7-layer CNN from scratch
        model = build_custom_cnn(input_shape)
        last_conv_layer = 'conv_5'  # Name of the last conv layer in custom model
        return model, last_conv_layer
    else:
        raise ValueError(f"Model {base_model_name} not supported")
    
    # Freeze base model layers
    for layer in base_model.layers:
        layer.trainable = trainable
    
    # Add custom top layers
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.3)(x)
    predictions = Dense(1, activation='sigmoid')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    
    # Compile model
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(), tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
    )
    
    return model, last_conv_layer

# 7. Custom CNN model
def build_custom_cnn(input_shape=(224, 224, 3)):
    """
    Build a custom 7-layer CNN suitable for fundus image classification
    """
    model = Sequential([
        # Input layer
        Input(shape=input_shape),
        
        # Layer 1: First Convolutional Block
        Conv2D(32, (3, 3), activation='relu', padding='same', name='conv_1'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        
        # Layer 2: Second Convolutional Block
        Conv2D(64, (3, 3), activation='relu', padding='same', name='conv_2'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        
        # Layer 3: Third Convolutional Block
        Conv2D(128, (3, 3), activation='relu', padding='same', name='conv_3'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        
        # Layer 4: Fourth Convolutional Block
        Conv2D(256, (3, 3), activation='relu', padding='same', name='conv_4'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        
        # Layer 5: Fifth Convolutional Block (for feature extraction)
        Conv2D(512, (3, 3), activation='relu', padding='same', name='conv_5'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        
        # Layer 6: Flattening and Dense layer
        Flatten(),
        Dense(512, activation='relu'),
        Dropout(0.4),
        
        # Layer 7: Output layer
        Dense(1, activation='sigmoid')
    ])
    
    # Compile the model
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(), tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
    )
    
    return model

# 8. Training with callbacks
def train_model(model, train_generator, val_generator, model_name, epochs=50):
    """
    Train model with appropriate callbacks
    """
    # Create callbacks
    checkpoint = ModelCheckpoint(
        f'best_{model_name}.h5',
        monitor='val_auc',
        mode='max',
        save_best_only=True,
        verbose=1
    )
    
    early_stopping = EarlyStopping(
        monitor='val_auc',
        patience=10,
        restore_best_weights=True,
        mode='max'
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_auc',
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        mode='max',
        verbose=1
    )
    
    # Train model
    history = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=val_generator,
        callbacks=[checkpoint, early_stopping, reduce_lr]
    )
    
    return model, history

# 9. Model evaluation function
def evaluate_model(model, test_generator):
    """
    Evaluate model on test set
    """
    # Get predictions
    test_generator.reset()
    y_pred = model.predict(test_generator)
    y_pred_binary = (y_pred > 0.5).astype(int).flatten()
    
    # Get true labels
    y_true = test_generator.classes
    
    # Calculate metrics
    cm = confusion_matrix(y_true, y_pred_binary)
    report = classification_report(y_true, y_pred_binary)
    
    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Normal', 'ARMD'],
                yticklabels=['Normal', 'ARMD'])
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.show()
    
    # Print report
    print(report)
    
    # ROC curve
    fpr, tpr, _ = roc_curve(y_true, y_pred)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.3f}')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc='lower right')
    plt.show()
    
    return y_pred, y_true

# 10. Helper function to plot training history
def plot_training_history(history1, history2=None, model_name="Model"):
    """
    Plot training and validation metrics for both training phases
    """
    metrics = ['loss', 'accuracy', 'auc']
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # If we have two training phases
    if history2:
        # Combine histories
        combined_epochs = len(history1.history['loss']) + len(history2.history['loss'])
        epochs_range1 = range(1, len(history1.history['loss']) + 1)
        epochs_range2 = range(len(history1.history['loss']) + 1, combined_epochs + 1)
        
        for i, metric in enumerate(metrics):
            # Plot Phase 1
            axes[i].plot(epochs_range1, history1.history[metric], 'b-', label=f'Training Phase 1')
            axes[i].plot(epochs_range1, history1.history[f'val_{metric}'], 'b--', label=f'Validation Phase 1')
            
            # Plot Phase 2
            axes[i].plot(epochs_range2, history2.history[metric], 'r-', label=f'Training Phase 2')
            axes[i].plot(epochs_range2, history2.history[f'val_{metric}'], 'r--', label=f'Validation Phase 2')
            
            axes[i].set_title(f'{metric.capitalize()}')
            axes[i].set_xlabel('Epochs')
            axes[i].set_ylabel(metric.capitalize())
            axes[i].legend()
            axes[i].grid(True)
    # If we only have one training phase (for CustomCNN)
    else:
        epochs_range = range(1, len(history1.history['loss']) + 1)
        
        for i, metric in enumerate(metrics):
            axes[i].plot(epochs_range, history1.history[metric], 'b-', label=f'Training')
            axes[i].plot(epochs_range, history1.history[f'val_{metric}'], 'b--', label=f'Validation')
            
            axes[i].set_title(f'{metric.capitalize()}')
            axes[i].set_xlabel('Epochs')
            axes[i].set_ylabel(metric.capitalize())
            axes[i].legend()
            axes[i].grid(True)
    
    plt.suptitle(f'Training Metrics for {model_name}')
    plt.tight_layout()
    plt.show()

# 11. GradCAM visualization
def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=0):
    """
    Create a GradCAM heatmap to visualize model focus
    """
    # Create a model that maps the input image to the activations of the last conv layer
    grad_model = tf.keras.models.Model(
        [model.inputs], 
        [model.get_layer(last_conv_layer_name).output, model.output]
    )
    
    # Compute gradients
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        class_channel = preds[:, pred_index]
    
    # Gradient of the output with respect to the output feature map
    grads = tape.gradient(class_channel, last_conv_layer_output)
    
    # Vector where each entry is the mean intensity of the gradient over a channel
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # Weight feature maps with gradient importance
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    
    # Normalize heatmap
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    
    return heatmap.numpy()

def visualize_gradcam(img_array, original_path, model, last_conv_layer_name, class_name):
    """
    Create and display GradCAM visualization for an image
    """
    # Generate heatmap
    pred = model.predict(img_array)
    pred_class = int(pred[0][0] > 0.5)
    pred_label = "ARMD" if pred_class == 1 else "Normal"
    confidence = pred[0][0] if pred_class == 1 else 1 - pred[0][0]
    
    heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer_name)
    
    # Load original image for display
    original_img = cv2.imread(original_path)
    original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    original_img = cv2.resize(original_img, (224, 224))
    
    # Create heatmap overlay
    heatmap_img = np.uint8(255 * heatmap)
    heatmap_img = cv2.resize(heatmap_img, (224, 224))
    heatmap_img = cv2.applyColorMap(heatmap_img, cv2.COLORMAP_JET)
    superimposed_img = cv2.addWeighted(original_img, 0.6, heatmap_img, 0.4, 0)
    
    # Display
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].imshow(original_img)
    ax[0].set_title(f'Original Image ({class_name})')
    ax[0].axis('off')
    
    ax[1].imshow(superimposed_img)
    ax[1].set_title(f'Predicted: {pred_label} ({confidence:.2%})')
    ax[1].axis('off')
    
    plt.tight_layout()
    plt.show()

# 12. Compare ROC curves for all models and ensemble
def plot_comparative_roc(trained_models, y_true, ensemble_preds):
    """
    Plot ROC curves for all individual models and ensemble
    """
    plt.figure(figsize=(10, 8))
    
    # Plot individual model ROC curves
    for model_name, model_data in trained_models.items():
        fpr, tpr, _ = roc_curve(y_true, model_data['predictions'])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.3f})')
    
    # Plot ensemble ROC curve
    fpr, tpr, _ = roc_curve(y_true, ensemble_preds)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, 'k-', linewidth=2, label=f'Ensemble (AUC = {roc_auc:.3f})')
    
    # Plot diagonal line
    plt.plot([0, 1], [0, 1], 'k--')
    
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve Comparison')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.show()

# 13. Main execution function
def main():
    # Set paths
    data_dir = 'path/to/fundus_dataset'  # Update with your dataset path
    
    # Load data
    print("Loading data...")
    data_df = load_data(data_dir)
    
    # EDA
    print("\nVisualizing sample images...")
    visualize_samples(data_df)
    
    # Visualize preprocessing on sample images
    print("\nVisualizing preprocessing effects...")
    run_preprocessing_visualization(data_df, num_samples=5)
    
    # Handle class imbalance if necessary
    class_counts = data_df['class'].value_counts()
    if class_counts.max() / class_counts.min() > 1.5:  # If imbalanced
        print("\nDetected class imbalance. Applying class weights...")
        class_weights = {
            0: len(data_df) / (2 * len(data_df[data_df['class'] == 'normal'])),
            1: len(data_df) / (2 * len(data_df[data_df['class'] == 'armd']))
        }
        print(f"Class weights: {class_weights}")
    else:
        class_weights = None
    
    # Train-val-test split
    print("\nSplitting dataset into train/validation/test sets...")
    train_df, temp_df = train_test_split(
        data_df, 
        test_size=0.3, 
        stratify=data_df['class'],
        random_state=42
    )
    
    val_df, test_df = train_test_split(
        temp_df, 
        test_size=0.5, 
        stratify=temp_df['class'],
        random_state=42
    )
    
    print(f"Training: {len(train_df)} images")
    print(f"Validation: {len(val_df)} images")
    print(f"Test: {len(test_df)} images")
    
    # Create data generators with on-the-fly preprocessing
    print("\nSetting up data generators...")
    crop_size = (224, 224)
    train_gen, val_gen, test_gen = create_data_generators(
        train_df, val_df, test_df, 
        batch_size=16, 
        target_size=(256, 256),
        crop_size=crop_size
    )
    
    # Train models
    models_to_train = [
        'ResNet50',
        'DenseNet121',
        'EfficientNetB0', 
        'MobileNetV3Large',
        'CustomCNN'
    ]
    
    trained_models = {}
    
    for model_name in models_to_train:
        print(f"\n{'='*50}")
        print(f"Training {model_name}...")
        print(f"{'='*50}")
        
        if model_name == 'CustomCNN':
            # For CustomCNN, we don't have transfer learning phases
            model, last_conv_layer = build_model(model_name, input_shape=(crop_size[0], crop_size[1], 3))
            model, history = train_model(model, train_gen, val_gen, model_name, epochs=50)
            
            # Plot training history
            plot_training_history(history, model_name=model_name)
            
        else:
            # For transfer learning models:
            # Phase 1: Train only top layers
            model, last_conv_layer = build_model(model_name, input_shape=(crop_size[0], crop_size[1], 3), trainable=False)
            model, history1 = train_model(model, train_gen, val_gen, f"{model_name}_phase1", epochs=20)
            
            # Phase 2: Fine-tune deeper layers
            print(f"\nFine-tuning {model_name}...")
            for layer in model.layers[-20:]:
                layer.trainable = True
                
            model.compile(
                optimizer=Adam(learning_rate=1e-5),
                loss='binary_crossentropy',
                metrics=['accuracy', tf.keras.metrics.AUC(), tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
            )
            
            model, history2 = train_model(model, train_gen, val_gen, f"{model_name}_phase2", epochs=30)
            
            # Plot training history
            plot_training_history(history1, history2, model_name=model_name)
        
        # Evaluate
        print(f"\nEvaluating {model_name}...")
        y_pred, y_true = evaluate_model(model, test_gen)
        
        # Save model information
        trained_models[model_name] = {
            'model': model,
            'last_conv_layer': last_conv_layer,
            'predictions': y_pred,
            'true_labels': y_true
        }
        
        # GradCAM visualization for a few samples
        print(f"\nGenerating GradCAM visualizations for {model_name}...")
        for class_name in ['normal', 'armd']:
            sample = data_df[data_df['class'] == class_name].sample(1).iloc[0]
            # For GradCAM, we need to manually preprocess the image
            img = preprocess_image(sample['image_path'], 
                                  target_size=(256, 256), 
                                  crop_size=(224, 224))
            img_array = np.expand_dims(img, axis=0)
            visualize_gradcam(img_array, sample['image_path'], model, last_conv_layer, class_name)
    
    # Continue from where your main function left off
    # Ensemble predictions
    print("\n" + "="*50)
    print("Creating ensemble predictions...")
    
    # Get all predictions
    all_preds = np.array([model_data['predictions'] for model_data in trained_models.values()])
    
    # Simple average ensemble
    ensemble_preds = np.mean(all_preds, axis=0)
    
    # Convert to binary predictions
    ensemble_binary_preds = (ensemble_preds > 0.5).astype(int).flatten()
    
    # Evaluate ensemble predictions
    cm = confusion_matrix(y_true, ensemble_binary_preds)
    report = classification_report(y_true, ensemble_binary_preds)
    
    # Plot confusion matrix for ensemble
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Normal', 'ARMD'],
                yticklabels=['Normal', 'ARMD'])
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Ensemble Model Confusion Matrix')
    plt.show()
    
    # Print classification report for ensemble
    print("Ensemble Classification Report:")
    print(report)
    
    # Plot comparative ROC curves
    print("\nPlotting comparative ROC curves...")
    plot_comparative_roc(trained_models, y_true, ensemble_preds)
    
    # Calculate and print model performances
    print("\n" + "="*50)
    print("Model Performance Summary:")
    print("="*50)
    performance_metrics = {}
    
    for model_name, model_data in trained_models.items():
        preds = model_data['predictions']
        binary_preds = (preds > 0.5).astype(int).flatten()
        
        accuracy = np.mean(binary_preds == y_true)
        precision = precision_score(y_true, binary_preds)
        recall = recall_score(y_true, binary_preds)
        f1 = f1_score(y_true, binary_preds)
        roc_auc = roc_auc_score(y_true, preds)
        
        performance_metrics[model_name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc': roc_auc
        }
    
    # Add ensemble metrics
    accuracy = np.mean(ensemble_binary_preds == y_true)
    precision = precision_score(y_true, ensemble_binary_preds)
    recall = recall_score(y_true, ensemble_binary_preds)
    f1 = f1_score(y_true, ensemble_binary_preds)
    roc_auc = roc_auc_score(y_true, ensemble_preds)
    
    performance_metrics['Ensemble'] = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': roc_auc
    }
    
    # Convert to DataFrame for better visualization
    metrics_df = pd.DataFrame(performance_metrics).T
    
    # Print metrics
    print(metrics_df)
    
    # Plot metrics comparison
    plot_comparative_metrics(metrics_df)
    
    # Save best model
    best_model_name = metrics_df['auc'].idxmax()
    if best_model_name != 'Ensemble':
        print(f"\nSaving best performing model: {best_model_name}")
        best_model = trained_models[best_model_name]['model']
        best_model.save(f'best_fundus_classifier_{best_model_name}.h5')
        
        # Example of misclassified images analysis
        print("\nAnalyzing misclassified images...")
        analyze_misclassifications(
            best_model, 
            test_df, 
            y_true, 
            trained_models[best_model_name]['predictions'],
            trained_models[best_model_name]['last_conv_layer']
        )
    else:
        print("\nBest model is the ensemble. Saving individual models...")
        # Save all models for ensemble inference
        for model_name, model_data in trained_models.items():
            model_data['model'].save(f'ensemble_fundus_classifier_{model_name}.h5')
    
    print("\nTraining and evaluation complete.")
    return trained_models, performance_metrics

# Additional helper functions to add:

def plot_comparative_metrics(metrics_df):
    """
    Plot comparative metrics for all models
    """
    metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    
    plt.figure(figsize=(15, 8))
    
    # Plot metrics for each model
    metrics_df[metrics].plot(kind='bar', figsize=(15, 8))
    
    plt.title('Performance Metrics Comparison')
    plt.ylabel('Score')
    plt.xlabel('Model')
    plt.xticks(rotation=45)
    plt.legend(loc='lower right')
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    # Also create individual plots for each metric
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    
    for i, metric in enumerate(metrics):
        axes[i].bar(metrics_df.index, metrics_df[metric])
        axes[i].set_title(f'{metric.upper()}')
        axes[i].set_ylim(0.5, 1.0)  # Set y-axis range for better comparison
        axes[i].set_xticklabels(metrics_df.index, rotation=45)
        
    plt.tight_layout()
    plt.show()

def analyze_misclassifications(model, test_df, y_true, y_pred, last_conv_layer):
    """
    Analyze and visualize misclassified images
    """
    # Get binary predictions
    y_pred_binary = (y_pred > 0.5).astype(int).flatten()
    
    # Find misclassified indices
    misclassified_idx = np.where(y_pred_binary != y_true)[0]
    
    if len(misclassified_idx) == 0:
        print("No misclassifications found!")
        return
    
    # Get sample of misclassified images (up to 10)
    sample_size = min(10, len(misclassified_idx))
    sample_idx = np.random.choice(misclassified_idx, sample_size, replace=False)
    
    # Reset index to use iloc
    test_df_reset = test_df.reset_index(drop=True)
    
    # Set up plot
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.flatten()
    
    for i, idx in enumerate(sample_idx[:10]):  # Show up to 10 examples
        sample_path = test_df_reset.iloc[idx]['image_path']
        true_class = "ARMD" if y_true[idx] == 1 else "Normal"
        pred_class = "ARMD" if y_pred_binary[idx] == 1 else "Normal"
        confidence = y_pred[idx][0] if y_pred_binary[idx] == 1 else 1 - y_pred[idx][0]
        
        # Process image for display
        img = preprocess_image(sample_path, target_size=(224, 224), crop_size=(224, 224))
        
        # Generate GradCAM for explanation
        img_array = np.expand_dims(img, axis=0)
        heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer)
        
        # Load original image for display
        original_img = cv2.imread(sample_path)
        original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
        original_img = cv2.resize(original_img, (224, 224))
        
        # Create heatmap overlay
        heatmap_img = np.uint8(255 * heatmap)
        heatmap_img = cv2.resize(heatmap_img, (224, 224))
        heatmap_img = cv2.applyColorMap(heatmap_img, cv2.COLORMAP_JET)
        superimposed_img = cv2.addWeighted(original_img, 0.6, heatmap_img, 0.4, 0)
        
        # Display
        axes[i].imshow(superimposed_img)
        axes[i].set_title(f"True: {true_class}, Pred: {pred_class}\nConf: {confidence:.2%}")
        axes[i].axis('off')
    
    # Remove unused subplots
    for i in range(len(sample_idx), 10):
        fig.delaxes(axes[i])
    
    plt.tight_layout()
    plt.suptitle("Misclassified Images with GradCAM Visualization", y=1.02, fontsize=16)
    plt.show()

def weighted_ensemble_predictions(trained_models, y_true=None):
    """
    Create weighted ensemble predictions based on validation AUC scores
    If y_true is provided, optimal weights are calculated
    Otherwise, equal weights are used
    """
    all_preds = []
    model_names = []
    
    for model_name, model_data in trained_models.items():
        all_preds.append(model_data['predictions'])
        model_names.append(model_name)
    
    all_preds = np.array(all_preds)
    
    if y_true is not None:
        # Calculate AUC for each model
        weights = []
        for i, preds in enumerate(all_preds):
            roc_auc = roc_auc_score(y_true, preds)
            weights.append(roc_auc)
        
        # Normalize weights
        weights = np.array(weights) / sum(weights)
        
        print("Ensemble weights based on AUC:")
        for name, weight in zip(model_names, weights):
            print(f"{name}: {weight:.4f}")
    else:
        # Equal weights
        weights = np.ones(len(all_preds)) / len(all_preds)
    
    # Apply weights
    weighted_preds = np.zeros_like(all_preds[0])
    for i, preds in enumerate(all_preds):
        weighted_preds += weights[i] * preds
    
    return weighted_preds

# Add an inference function for future use
def predict_fundus_image(image_path, model, preprocess=True):
    """
    Make prediction on a single fundus image
    """
    if preprocess:
        img = preprocess_image(image_path, target_size=(256, 256), crop_size=(224, 224))
    else:
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (224, 224))
        img = img / 255.0
    
    img_array = np.expand_dims(img, axis=0)
    prediction = model.predict(img_array)[0][0]
    
    # Return prediction probability and class
    pred_class = "ARMD" if prediction > 0.5 else "Normal"
    confidence = prediction if prediction > 0.5 else 1 - prediction
    
    return {
        'class': pred_class,
        'probability': prediction,
        'confidence': confidence
    }

# Add a function to create ensemble inference
def create_ensemble_inference_function(model_paths):
    """
    Create a function that can make ensemble predictions using saved models
    """
    # Load all models
    models = []
    for path in model_paths:
        model = tf.keras.models.load_model(path)
        models.append(model)
    
    def ensemble_predict(image_path, preprocess=True):
        """
        Make an ensemble prediction on a single fundus image
        """
        if preprocess:
            img = preprocess_image(image_path, target_size=(256, 256), crop_size=(224, 224))
        else:
            img = cv2.imread(image_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (224, 224))
            img = img / 255.0
        
        img_array = np.expand_dims(img, axis=0)
        
        # Get predictions from all models
        predictions = []
        for model in models:
            pred = model.predict(img_array)[0][0]
            predictions.append(pred)
        
        # Average predictions
        ensemble_pred = np.mean(predictions)
        
        # Return prediction probability and class
        pred_class = "ARMD" if ensemble_pred > 0.5 else "Normal"
        confidence = ensemble_pred if ensemble_pred > 0.5 else 1 - ensemble_pred
        
        return {
            'class': pred_class,
            'probability': ensemble_pred,
            'confidence': confidence,
            'individual_predictions': predictions
        }
    
    return ensemble_predict

# Add this at the bottom of your script
if __name__ == "__main__":
    # Add necessary imports for new functions
    from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
    
    # Run main function
    trained_models, performance_metrics = main()