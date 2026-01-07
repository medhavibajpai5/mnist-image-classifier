import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, Input
from sklearn.metrics import classification_report, confusion_matrix

# 1. Setup & Config
# =================
BATCH_SIZE = 64
EPOCHS = 5
MODEL_DIR = 'model'
MODEL_PATH = os.path.join(MODEL_DIR, 'cnn_model.h5')

# Create model directory if it doesn't exist
os.makedirs(MODEL_DIR, exist_ok=True)

print("Loading and preprocessing MNIST dataset...")

# 2. Dataset Loading & Preprocessing
# ==================================
# Load MNIST dataset (images are 28x28 grayscale)
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Normalization: Scale pixel values to 0-1
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# Reshaping: Add channel dimension (28, 28, 1) for CNN
x_train = np.expand_dims(x_train, axis=-1)
x_test = np.expand_dims(x_test, axis=-1)

print(f"Training shape: {x_train.shape}, Test shape: {x_test.shape}")

# 3. Model Architecture (CNN)
# ===========================
model = models.Sequential([
    # Explicit Input Layer to silence warnings
    Input(shape=(28, 28, 1)),
    
    # First Convolutional Block
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    # Second Convolutional Block
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    # Classification Head
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax') # 10 classes for digits 0-9
])

# Compile Model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# 4. Model Training
# =================
print("\nStarting training...")
# FIXED: Changed model.train to model.fit
history = model.fit(x_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, validation_split=0.1)

# 5. Evaluation
# =============
print("\nEvaluating on test set...")
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"Test Accuracy: {test_acc:.4f}")
print(f"Test Loss: {test_loss:.4f}")

# Generate Classification Report
y_pred = model.predict(x_test)
y_pred_classes = np.argmax(y_pred, axis=1)

print("\nClassification Report:")
print(classification_report(y_test, y_pred_classes))

# 6. Save Model
# =============
model.save(MODEL_PATH)
print(f"\nModel saved to {MODEL_PATH}")

# 7. Visualization
# ================
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']
epochs_range = range(EPOCHS)

plt.figure(figsize=(12, 4))

# Plot Accuracy
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label='Training Accuracy')
plt.plot(epochs_range, val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')

# Plot Loss
plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label='Training Loss')
plt.plot(epochs_range, val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')

# Save plot instead of showing it (better for remote/headless execution)
plt.savefig('training_results.png')
print("Training plots saved as 'training_results.png'")