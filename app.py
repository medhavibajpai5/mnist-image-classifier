import os
import numpy as np
import tensorflow as tf
from flask import Flask, request, render_template, redirect, url_for
from PIL import Image

app = Flask(__name__)
model = None

# Load model once at startup
MODEL_PATH = os.path.join('model', 'cnn_model.h5')

def load_trained_model():
    global model
    if os.path.exists(MODEL_PATH):
        print("Loading model...")
        model = tf.keras.models.load_model(MODEL_PATH)
        print("Model loaded successfully.")
    else:
        print(f"Model not found at {MODEL_PATH}. Please run train.py first.")

def preprocess_image(image):
    # 1. Convert to Grayscale (L mode)
    image = image.convert('L')
    # 2. Resize to 28x28 (MNIST standard)
    image = image.resize((28, 28))
    # 3. Convert to numpy array
    img_array = np.array(image)
    # 4. Normalize pixel values (0-1)
    img_array = img_array.astype('float32') / 255.0
    # 5. Reshape to batch format (1, 28, 28, 1)
    img_array = np.expand_dims(img_array, axis=0) # Batch dimension
    img_array = np.expand_dims(img_array, axis=-1) # Channel dimension
    return img_array

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    
    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        
        file = request.files['file']
        
        if file.filename == '':
            return redirect(request.url)
            
        if file and model:
            try:
                # Process image directly from memory
                image = Image.open(file.stream)
                processed_img = preprocess_image(image)
                
                # Predict
                probs = model.predict(processed_img)
                predicted_class = np.argmax(probs)
                confidence = np.max(probs) * 100
                
                prediction = f"Digit: {predicted_class} (Confidence: {confidence:.2f}%)"
            except Exception as e:
                prediction = f"Error processing image: {str(e)}"
        elif not model:
             prediction = "Model not loaded. Please run train.py first."

    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    load_trained_model()
    app.run(debug=True, port=5000)