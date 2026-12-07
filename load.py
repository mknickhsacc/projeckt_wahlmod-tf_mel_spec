import os
import pathlib

import keras.saving
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import requests
import seaborn as sns
import tensorflow as tf

from tensorflow.keras import layers
from tensorflow.keras import models
from IPython import display

import tensorflow as tf

#Gemini - python download file from url and save to directory
def download_file(url, target_directory, custom_filename=None):
    # 1. Ensure the directory exists (creates it if it doesn't)
    dir_path = pathlib.Path(target_directory)
    dir_path.mkdir(parents=True, exist_ok=True)

    # 2. Determine the file name from the URL if not provided
    filename = custom_filename or url.split("/")[-1]
    file_path = dir_path / filename

    # 3. Stream the download
    print(f"Downloading {filename}...")
    with requests.get(url, stream=True) as response:
        response.raise_for_status()  # Raise an error for bad responses (404, 500, etc.)

        with open(file_path, "wb") as file:
            for chunk in response.iter_content(chunk_size=8192):
                file.write(chunk)

    print(f"✅ Saved to: {file_path}")


model = keras.saving.load_model("my_model.keras")

# Example Usage:
download_file("http://192.168.4.1/mel_buf", "./", "current_mel")

mel_buf = tf.io.read_file(str('./current_mel'))

label_names = ['an', 'aus', 'kalt', 'warm', 'wasser']
data = np.fromfile("./current_mel", dtype='<f4')
if data.size != 40 * 85:
    raise ValueError(f"./current_mel: expected {40 * 85} floats, got {data.size}")

in_dat = data.reshape(85, 40).T.astype(np.float32)
x = in_dat.T[np.newaxis, ..., np.newaxis]
logits = model.predict(x, verbose=0)[0]
e = np.exp(logits - np.max(logits))
probs = e / e.sum()
order = np.argsort(probs)[::-1]
top = [(label_names[i], float(probs[i])) for i in order[:3]]
label, prob, top = top[0][0], top[0][1], top
print(f"Prediction: {label} ({prob:.1%})")
for name, p in top:
    print(f"  {name}: {p:.1%}")

#prediction = model(x)
#x_labels = ['down', 'go', 'left', 'no', 'right', 'stop', 'up', 'yes']
#plt.bar(x_labels, tf.nn.softmax(prediction[0]))
#plt.title('No')
#plt.show()
#
#display.display(display.Audio(waveform, rate=16000))