import tensorflow as tf
from PIL import Image
import numpy as np
import random

def save_sample_digit():
    print("Loading MNIST data...")
    # Load the MNIST dataset (only need the test set)
    (_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    # Select a random index
    random_idx = random.randint(0, len(x_test) - 1)
    
    # Get the image data and label
    image_data = x_test[random_idx]
    label = y_test[random_idx]

    # Create an image from the numpy array
    # MNIST images are grayscale, so we use mode 'L'
    img = Image.fromarray(image_data, mode='L')
    
    # Save the image
    filename = f"sample_digit_{label}.png"
    img.save(filename)
    
    print(f"✅ Saved a sample image of the digit '{label}' as '{filename}'")
    print("You can now upload this file to your Flask app.")

if __name__ == "__main__":
    save_sample_digit()