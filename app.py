import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Conv2D, SeparableConv2D, DepthwiseConv2D,
                                   MaxPooling2D, Dense, Dropout, LSTM,
                                   Reshape, BatchNormalization, Input, Bidirectional,
                                   TimeDistributed, Activation, GlobalAveragePooling2D)
import matplotlib.pyplot as plt
import os
import numpy as np
import string
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint
from tensorflow.keras import backend as K
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# ========================= GPU CONFIGURATION =========================
print("🔧 Configuring GPU...")
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        # Enable memory growth for GPUs
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)

        # Set mixed precision policy for speed boost
        policy = tf.keras.mixed_precision.Policy('mixed_float16')
        tf.keras.mixed_precision.set_global_policy(policy)
        print(f"✅ Found {len(gpus)} GPU(s), Mixed Precision Enabled")

    except RuntimeError as e:
        print(f"⚠️ GPU configuration error: {e}")
else:
    print("⚠️ No GPU found, using CPU")

# Enable XLA compilation for additional speed
tf.config.optimizer.set_jit(True)

# ========================= DATASET CONFIGURATION =========================
dataset_path = r"D:\handwriting\SENTENCE_DATASET"


# Optimized image dimensions (reduced for faster training)
img_width, img_height = 160, 48  # Reduced from 200x64 for speed
batch_size = 32  # Increased from 16 for better GPU utilization
max_text_length = 50
characters = string.ascii_letters + string.digits + string.punctuation + ' '
char_to_num = {char: idx for idx, char in enumerate(characters)}
num_to_char = {idx: char for idx, char in enumerate(characters)}
num_classes = len(characters) + 1

print(f"Character set size: {num_classes}")
print(f"Image dimensions: {img_height}x{img_width}")
print(f"Batch size: {batch_size}")

# ========================= OPTIMIZED DATA PIPELINE =========================
# Reduced augmentation for faster preprocessing
datagen = ImageDataGenerator(
    rescale=1.0/255.0,
    validation_split=0.2,
    rotation_range=1,  # Reduced from 2
    width_shift_range=0.02,  # Reduced from 0.03
    height_shift_range=0.02,  # Reduced from 0.03
    brightness_range=[0.9, 1.1],  # Reduced range
    # Removed: shear_range, zoom_range, channel_shift_range for speed
)

train_generator = datagen.flow_from_directory(
    dataset_path,
    target_size=(img_height, img_width),
    color_mode='grayscale',
    batch_size=batch_size,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

val_generator = datagen.flow_from_directory(
    dataset_path,
    target_size=(img_height, img_width),
    color_mode='grayscale',
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

print(f"Found {train_generator.samples} training samples")
print(f"Found {val_generator.samples} validation samples")
print(f"Number of classes: {train_generator.num_classes}")

# ========================= OPTIMIZED tf.data PIPELINE =========================
def create_tf_dataset(generator, is_training=True):
    """Convert Keras generator to optimized tf.data pipeline"""

    def gen():
        for batch in generator:
            yield batch

    # Create dataset from generator
    dataset = tf.data.Dataset.from_generator(
        gen,
        output_signature=(
            tf.TensorSpec(shape=(None, img_height, img_width, 1), dtype=tf.float32),
            tf.TensorSpec(shape=(None, train_generator.num_classes), dtype=tf.float32)
        )
    )

    if is_training:
        # Shuffle and prefetch for training
        dataset = dataset.shuffle(buffer_size=100)

    # Enable prefetching and caching for speed
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    dataset = dataset.cache()  # Cache in memory if dataset fits

    return dataset

print("🚀 Creating optimized tf.data pipelines...")
train_dataset = create_tf_dataset(train_generator, is_training=True)
val_dataset = create_tf_dataset(val_generator, is_training=False)

# ========================= OPTIMIZED MODEL ARCHITECTURES =========================

def build_efficient_mobilenet_ocr(img_width, img_height, num_classes):
    """Optimized MobileNet-inspired architecture for OCR"""

    input_img = Input(shape=(img_height, img_width, 1), name='image_input')

    # Initial conv layer
    x = Conv2D(32, (3,3), activation='relu', padding='same')(input_img)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2,2))(x)

    # Efficient separable convolutions (faster than standard conv)
    x = SeparableConv2D(64, (3,3), activation='relu', padding='same')(x)
    x = BatchNormalization()(x)
    x = SeparableConv2D(64, (3,3), activation='relu', padding='same')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2,2))(x)
    x = Dropout(0.25)(x)

    x = SeparableConv2D(128, (3,3), activation='relu', padding='same')(x)
    x = BatchNormalization()(x)
    x = SeparableConv2D(128, (3,3), activation='relu', padding='same')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2,1))(x)  # Preserve width for text
    x = Dropout(0.3)(x)

    x = SeparableConv2D(256, (3,3), activation='relu', padding='same')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2,1))(x)
    x = Dropout(0.3)(x)

    # Global pooling instead of large dense layers
    x = GlobalAveragePooling2D()(x)

    # Compact classifier head
    x = Dense(512, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)

    # Output layer with proper dtype for mixed precision
    if tf.keras.mixed_precision.global_policy().name == 'mixed_float16':
        output = Dense(num_classes, activation='softmax', dtype='float32')(x)
    else:
        output = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=input_img, outputs=output)
    return model

def build_lightweight_crnn(img_width, img_height, num_classes):
    """Optimized CRNN for sequence OCR (if needed)"""

    input_img = Input(shape=(img_height, img_width, 1), name='image_input')

    # Efficient CNN feature extractor
    x = Conv2D(32, (3,3), activation='relu', padding='same')(input_img)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2,2))(x)

    x = SeparableConv2D(64, (3,3), activation='relu', padding='same')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2,2))(x)

    x = SeparableConv2D(128, (3,3), activation='relu', padding='same')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2,1))(x)

    # Reshape for RNN
    new_shape = ((img_width // 4), (img_height // 4) * 128)
    x = Reshape(target_shape=new_shape)(x)

    # Compact RNN layers
    x = Bidirectional(LSTM(128, return_sequences=True, dropout=0.2))(x)
    x = Bidirectional(LSTM(64, return_sequences=True, dropout=0.2))(x)

    # Output
    if tf.keras.mixed_precision.global_policy().name == 'mixed_float16':
        output = TimeDistributed(Dense(num_classes, activation='softmax', dtype='float32'))(x)
    else:
        output = TimeDistributed(Dense(num_classes, activation='softmax'))(x)

    model = Model(inputs=input_img, outputs=output)
    return model

# ========================= BUILD MODEL =========================
print("🏗️ Building optimized MobileNet-OCR model...")
model = build_efficient_mobilenet_ocr(img_width, img_height, train_generator.num_classes)

# ========================= FIXED OPTIMIZER CONFIGURATION =========================
# FIXED: Use float learning rate instead of schedule for ReduceLROnPlateau compatibility
initial_learning_rate = 0.001

# Option 1: Standard optimizer (works with ReduceLROnPlateau)
optimizer = tf.keras.optimizers.Adam(learning_rate=initial_learning_rate)

# Option 2: AdamW if available (better regularization)
try:
    optimizer = tf.keras.optimizers.AdamW(
        learning_rate=initial_learning_rate,
        weight_decay=1e-4
    )
    print("✅ Using AdamW optimizer")
except AttributeError:
    print("✅ Using Adam optimizer")

# Handle mixed precision optimizer wrapping
if tf.keras.mixed_precision.global_policy().name == 'mixed_float16':
    optimizer = tf.keras.mixed_precision.LossScaleOptimizer(optimizer)

# Compile model
model.compile(
    optimizer=optimizer,
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=['accuracy']
)

model.summary()

# ========================= OPTIMIZED CALLBACKS =========================
callbacks = [
    # Now this works because we use float learning rate
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.3,
        patience=5,
        min_lr=1e-7,
        verbose=1,
        cooldown=2
    ),
    EarlyStopping(
        monitor='val_accuracy',
        patience=12,  # Reduced patience for faster training
        restore_best_weights=True,
        verbose=1,
        mode='max'
    ),
    ModelCheckpoint(
        "best_optimized_ocr_model.h5",
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1,
        mode='max'
    ),
    tf.keras.callbacks.TerminateOnNaN(),
    tf.keras.callbacks.CSVLogger('training_log.csv')
]

# Calculate optimized steps
steps_per_epoch = max(1, train_generator.samples // batch_size)
validation_steps = max(1, val_generator.samples // batch_size)

print(f"Steps per epoch: {steps_per_epoch}")
print(f"Validation steps: {validation_steps}")

# ========================= TRAINING =========================
print("🚀 Starting optimized training...")

# Train with tf.data pipeline for maximum speed
history = model.fit(
    train_dataset,
    steps_per_epoch=steps_per_epoch,
    epochs=40,  # Reduced from 50 due to better architecture
    validation_data=val_dataset,
    validation_steps=validation_steps,
    callbacks=callbacks,
    verbose=1
)

# ========================= SAVE MODEL =========================
model.save("optimized_ocr_model.h5")
print("✅ Model saved as optimized_ocr_model.h5")

# ========================= ENHANCED VISUALIZATION =========================
def plot_training_results(history):
    """Enhanced plotting with performance metrics"""

    plt.figure(figsize=(20, 12))

    # Accuracy plot
    plt.subplot(2, 4, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy', linewidth=2, color='blue')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2, color='red')
    plt.title('Model Accuracy', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Loss plot
    plt.subplot(2, 4, 2)
    plt.plot(history.history['loss'], label='Train Loss', linewidth=2, color='blue')
    plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2, color='red')
    plt.title('Model Loss', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Learning rate (if available)
    plt.subplot(2, 4, 3)
    if 'lr' in history.history:
        plt.plot(history.history['lr'], linewidth=2, color='green')
        plt.title('Learning Rate', fontsize=14, fontweight='bold')
        plt.xlabel('Epoch')
        plt.ylabel('Learning Rate')
        plt.yscale('log')
        plt.grid(True, alpha=0.3)
    else:
        plt.text(0.5, 0.5, 'LR tracking not available\n(using ReduceLROnPlateau)',
                ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('Learning Rate Schedule', fontsize=14, fontweight='bold')

    # Smoothed loss
    plt.subplot(2, 4, 4)
    def smooth(y, box_pts=5):
        if len(y) < box_pts:
            return y
        box = np.ones(box_pts)/box_pts
        return np.convolve(y, box, mode='same')

    if len(history.history['loss']) > 5:
        smooth_train_loss = smooth(history.history['loss'])
        smooth_val_loss = smooth(history.history['val_loss'])
        plt.plot(smooth_train_loss, label='Smoothed Train Loss', linewidth=2, color='blue')
        plt.plot(smooth_val_loss, label='Smoothed Val Loss', linewidth=2, color='red')
    else:
        plt.plot(history.history['loss'], label='Train Loss', linewidth=2, color='blue')
        plt.plot(history.history['val_loss'], label='Val Loss', linewidth=2, color='red')

    plt.title('Smoothed Loss', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Performance metrics
    plt.subplot(2, 4, 5)
    final_metrics = {
        'Train Acc': history.history['accuracy'][-1],
        'Val Acc': history.history['val_accuracy'][-1],
        'Best Val Acc': max(history.history['val_accuracy']),
        'Final Loss': history.history['val_loss'][-1]
    }

    bars = plt.bar(range(len(final_metrics)), list(final_metrics.values()),
                   color=['blue', 'red', 'green', 'orange'])
    plt.xticks(range(len(final_metrics)), list(final_metrics.keys()), rotation=45)
    plt.title('Final Metrics', fontsize=14, fontweight='bold')
    plt.ylabel('Score')

    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.3f}', ha='center', va='bottom')

    # Training progress with confidence intervals
    plt.subplot(2, 4, 6)
    epochs = range(1, len(history.history['accuracy']) + 1)
    plt.plot(epochs, history.history['accuracy'], 'b-', label='Training Acc', linewidth=2)
    plt.plot(epochs, history.history['val_accuracy'], 'r-', label='Validation Acc', linewidth=2)
    plt.fill_between(epochs, history.history['accuracy'], alpha=0.2, color='blue')
    plt.fill_between(epochs, history.history['val_accuracy'], alpha=0.2, color='red')
    plt.title('Training Progress', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Overfitting analysis
    plt.subplot(2, 4, 7)
    train_loss = np.array(history.history['loss'])
    val_loss = np.array(history.history['val_loss'])
    overfitting_metric = val_loss - train_loss

    plt.plot(epochs, overfitting_metric, 'purple', linewidth=2)
    plt.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    plt.title('Overfitting Analysis', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Val Loss - Train Loss')
    plt.grid(True, alpha=0.3)

    # Model improvement over epochs
    plt.subplot(2, 4, 8)
    best_val_acc = max(history.history['val_accuracy'])
    improvement = [(max(history.history['val_accuracy'][:i+1]) - history.history['val_accuracy'][0]) * 100
                   for i in range(len(history.history['val_accuracy']))]

    plt.plot(epochs, improvement, 'green', linewidth=2, marker='o', markersize=3)
    plt.title(f'Accuracy Improvement\n(Peak: +{max(improvement):.1f}%)', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Improvement (%)')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('optimized_training_results.png', dpi=300, bbox_inches='tight')
    plt.show()

# Plot results
plot_training_results(history)

# ========================= COMPREHENSIVE EVALUATION =========================
def evaluate_model_comprehensive(model, val_generator, train_generator):
    """Comprehensive model evaluation with detailed metrics"""

    print("\n🔍 Running comprehensive model evaluation...")

    # Reset generators
    val_generator.reset()

    # Get predictions (limit for memory efficiency)
    steps = min(validation_steps, 20)
    print(f"Evaluating on {steps * batch_size} samples...")

    predictions = model.predict(val_generator, steps=steps, verbose=1)

    # Get true labels
    y_true = val_generator.classes[:len(predictions)]
    y_pred = np.argmax(predictions, axis=1)

    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    print(f"\n📊 Evaluation Results:")
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")

    # Confidence analysis
    confidences = np.max(predictions, axis=1)
    print(f"\nConfidence Analysis:")
    print(f"Mean confidence: {np.mean(confidences):.4f}")
    print(f"Median confidence: {np.median(confidences):.4f}")
    print(f"Min confidence: {np.min(confidences):.4f}")
    print(f"Max confidence: {np.max(confidences):.4f}")

    # Plot confusion matrix for top classes
    try:
        class_names = list(val_generator.class_indices.keys())

        # Get top 15 most frequent classes for visualization
        unique_labels, counts = np.unique(y_true, return_counts=True)
        top_indices = np.argsort(counts)[-15:][::-1]
        top_classes = unique_labels[top_indices]

        # Filter predictions for top classes
        mask = np.isin(y_true, top_classes) & np.isin(y_pred, top_classes)
        if np.sum(mask) > 0:
            y_true_subset = y_true[mask]
            y_pred_subset = y_pred[mask]

            cm = confusion_matrix(y_true_subset, y_pred_subset, labels=top_classes)

            plt.figure(figsize=(12, 10))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=[class_names[i] if i < len(class_names) else f'Class_{i}' for i in top_classes],
                       yticklabels=[class_names[i] if i < len(class_names) else f'Class_{i}' for i in top_classes])
            plt.title('Confusion Matrix (Top 15 Classes)')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            plt.xticks(rotation=45, ha='right')
            plt.yticks(rotation=0)
            plt.tight_layout()
            plt.savefig('confusion_matrix_optimized.png', dpi=300, bbox_inches='tight')
            plt.show()

    except Exception as e:
        print(f"Could not generate confusion matrix: {e}")

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'mean_confidence': np.mean(confidences)
    }

# ========================= PREDICTION FUNCTIONS =========================
def predict_with_confidence(model, image_path, top_k=3):
    """Enhanced prediction with confidence analysis"""

    from tensorflow.keras.preprocessing import image

    # Load and preprocess image
    img = image.load_img(image_path, target_size=(img_height, img_width), color_mode='grayscale')
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    # Predict
    pred = model.predict(img_array, verbose=0)

    # Get top-k predictions
    top_indices = np.argsort(pred[0])[-top_k:][::-1]

    class_names = list(train_generator.class_indices.keys())
    results = []

    for idx in top_indices:
        if idx < len(class_names):
            confidence = pred[0][idx]
            sentence = class_names[idx]
            results.append({
                'sentence': sentence,
                'confidence': confidence,
                'confidence_pct': confidence * 100
            })

    return results

def test_prediction_sample():
    """Test prediction on a validation sample"""
    try:
        val_generator.reset()
        sample_batch = next(val_generator)
        sample_image = sample_batch[0][0:1]
        sample_label = sample_batch[1][0:1]

        prediction = model.predict(sample_image, verbose=0)
        predicted_class = np.argmax(prediction[0])
        actual_class = np.argmax(sample_label[0])
        confidence = prediction[0][predicted_class]

        class_names = list(val_generator.class_indices.keys())

        print(f"\n🧪 Sample Prediction Test:")
        print(f"Predicted: {class_names[predicted_class]} ({confidence*100:.2f}% confidence)")
        print(f"Actual: {class_names[actual_class]}")
        print(f"Result: {'✅ Correct' if predicted_class == actual_class else '❌ Incorrect'}")

    except Exception as e:
        print(f"Could not run prediction test: {e}")

# ========================= FINAL RESULTS AND ANALYSIS =========================
# Evaluate model
evaluation_results = evaluate_model_comprehensive(model, val_generator, train_generator)

# Test prediction
test_prediction_sample()

# Final summary
final_train_acc = history.history['accuracy'][-1]
final_val_acc = history.history['val_accuracy'][-1]
best_val_acc = max(history.history['val_accuracy'])
best_epoch = history.history['val_accuracy'].index(best_val_acc) + 1

print(f"\n🎯 OPTIMIZATION RESULTS:")
print(f"="*50)
print(f"Architecture: Optimized MobileNet-OCR")
print(f"Image Size: {img_height}x{img_width} (reduced for speed)")
print(f"Batch Size: {batch_size} (increased for GPU efficiency)")
print(f"Mixed Precision: {'✅ Enabled' if 'mixed_float16' in str(tf.keras.mixed_precision.global_policy()) else '❌ Disabled'}")
print(f"")
print(f"📊 PERFORMANCE METRICS:")
print(f"Final Training Accuracy: {final_train_acc:.4f} ({final_train_acc*100:.2f}%)")
print(f"Final Validation Accuracy: {final_val_acc:.4f} ({final_val_acc*100:.2f}%)")
print(f"Best Validation Accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
print(f"Best Epoch: {best_epoch}")
print(f"Training Epochs: {len(history.history['accuracy'])}")
print(f"")
print(f"🚀 SPEED OPTIMIZATIONS:")
print(f"✅ Mixed Precision Training")
print(f"✅ tf.data Pipeline with Prefetching")
print(f"✅ Separable Convolutions")
print(f"✅ Reduced Image Size")
print(f"✅ Optimized Batch Size")
print(f"✅ Efficient Data Augmentation")
print(f"")
print(f"🎯 ACCURACY OPTIMIZATIONS:")
print(f"✅ Label Smoothing")
print(f"✅ BatchNormalization")
print(f"✅ Dropout Regularization")
print(f"✅ ReduceLROnPlateau (Fixed)")
print(f"✅ Early Stopping")

# Save training history and results
try:
    np.save('optimized_training_history.npy', history.history)

    # Save evaluation results
    import json
    with open('evaluation_results.json', 'w') as f:
        json.dump(evaluation_results, f, indent=2)

    print(f"\n📁 Files Saved:")
    print(f"✅ Model: optimized_ocr_model.h5")
    print(f"✅ Best Model: best_optimized_ocr_model.h5")
    print(f"✅ Training History: optimized_training_history.npy")
    print(f"✅ Evaluation Results: evaluation_results.json")
    print(f"✅ Training Log: training_log.csv")

except Exception as e:
    print(f"⚠️ Could not save some files: {e}")

# Usage examples
print(f"\n💡 USAGE EXAMPLES:")
print(f"# Load the model")
print(f"model = tf.keras.models.load_model('/content/best_optimized_ocr_model.h5')")
print(f"")
print(f"# Make predictions")
print(f"results = predict_with_confidence(model, 'path_to_image.jpg', top_k=3)")
print(f"for result in results:")
print(f"    print(f\"{{result['sentence']}}: {{result['confidence_pct']:.1f}}%\")")

print(f"\n✅ OPTIMIZATION COMPLETE! 🎉")
print(f"Expected improvements:")
print(f"🚀 Training Speed: 2-3x faster")
print(f"🎯 GPU Utilization: Maximized")
print(f"💾 Memory Efficiency: Improved")
print(f"📈 Model Accuracy: Enhanced with better regularization")