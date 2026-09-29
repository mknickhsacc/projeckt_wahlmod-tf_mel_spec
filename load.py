import os
import pathlib

import keras.saving
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf

from tensorflow.keras import layers
from tensorflow.keras import models
from IPython import display

import tensorflow as tf

model = keras.saving.load_model("my_model.keras")

# Convert the waveform to a spectrogram via a STFT (short form fourier transform).
def get_spectrogram(waveform):
  spectrogram = tf.signal.stft(
      waveform,
      #Each ft window covers 255 l16 audio samples
      #So each column in the image represents 255 audio samples
      frame_length=255,
      #Windows have 50% overlap (255/2=128)
      frame_step=128)
  #Result holds magnitude and phase as complex number
  #We only need the magnitude
  # Obtain the magnitude of the STFT.
  spectrogram = tf.abs(spectrogram)
  # Add a `channels` dimension, so that the spectrogram can be used
  # as image-like input data with convolution layers (which expect
  # shape (`batch_size`, `height`, `width`, `channels`).
  spectrogram = spectrogram[..., tf.newaxis]
  return spectrogram

x = tf.io.read_file(str('/home/as/tmp/untitled.wav'))
x, sample_rate = tf.audio.decode_wav(x, desired_channels=1, desired_samples=16000,)
x = tf.squeeze(x, axis=-1)
waveform = x
x = get_spectrogram(x)
x = x[tf.newaxis,...]

prediction = model(x)
x_labels = ['down', 'go', 'left', 'no', 'right', 'stop', 'up', 'yes']
plt.bar(x_labels, tf.nn.softmax(prediction[0]))
plt.title('No')
plt.show()

display.display(display.Audio(waveform, rate=16000))