import os
import pathlib

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf

from tensorflow.keras import layers
from tensorflow.keras import models
from IPython import display

import tensorflow as tf
print(tf.sysconfig.get_build_info())

#Use QtAgg to show plots
matplotlib.use('QtAgg')

# Set the seed value for experiment reproducibility.
seed = 42
tf.random.set_seed(seed)
np.random.seed(seed)

#Download speach commands
DATASET_PATH = 'data/mini_speech_commands'
data_dir = pathlib.Path(DATASET_PATH)
if not data_dir.exists():
  tf.keras.utils.get_file(
      'mini_speech_commands.zip',
      origin="http://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip",
      extract=True,
      cache_dir='.', cache_subdir='data')

#Build an array of all file/dirnames in data_dir
commands = np.array(tf.io.gfile.listdir(str(data_dir)))
#Remove README/DS_Store from the array
commands = commands[(commands != 'README.md') & (commands != '.DS_Store')]
print('Commands:', commands)

#Load a training dataset and a validation dataset from the dir
train_ds, val_ds = tf.keras.utils.audio_dataset_from_directory(
    directory=data_dir,
    #Data gets loaded into batches
    #While training the model gets one batch after another
    #This way not all batches have to be stored in memory at the same time
    batch_size=64,
    #20% of all data is for validation
    validation_split=0.2,
    seed=0,
    #Make all samples 1s long (16KHz audio)
    #Shorter ones will be 0 padded
    #Longer ones will be cut
    output_sequence_length=16000,
    #Return training and validation data sets
    subset='both')

label_names = np.array(train_ds.class_names)
print("label names:", label_names)

#Remove unneeded channel information from the data (it's always mono)
def squeeze(audio, labels):
  #Remove the last axis
  audio = tf.squeeze(audio, axis=-1)
  return audio, labels
train_ds = train_ds.map(squeeze, tf.data.AUTOTUNE)
val_ds = val_ds.map(squeeze, tf.data.AUTOTUNE)

#Split the validation dataset again (50/50) to get a separate test dataset
test_ds = val_ds.shard(num_shards=2, index=0)
val_ds = val_ds.shard(num_shards=2, index=1)

#Get the first batch with 64 elements
for example_audio, example_labels in train_ds.take(1):
  #64 elements/audio files in this batch, each with 16000 samples
  print(example_audio.shape)
  #64 labels in the batch, each audio file has a label
  print(example_labels.shape)

##Plot the first 9 audio files with their labels
#plt.figure(figsize=(16, 10))
#rows = 3
#cols = 3
#n = rows * cols
#for i in range(n):
#  plt.subplot(rows, cols, i+1)
#  audio_signal = example_audio[i]
#  plt.plot(audio_signal)
#  plt.title(label_names[example_labels[i]])
#  plt.yticks(np.arange(-1.2, 1.2, 0.2))
#  plt.ylim([-1.1, 1.1])
##Used to actually display the plot
##plt.show()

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

#Print information about the spectrogram
label = label_names[example_labels[0]]
waveform = example_audio[0]
spectrogram = get_spectrogram(waveform)
print('Label:', label)
#16000 -> number of samples
print('Waveform shape:', waveform.shape)
#columns: 124 -> In 16k samples there fit 124 windows of size 255 (with a 50% overlap, so 128)
#rows:    129 -> number of frequency bins, automatically chosen by tf.signal.stft
print('Spectrogram shape:', spectrogram.shape)


##Plot the spectrogram
#def plot_spectrogram(spectrogram, ax):
#  if len(spectrogram.shape) > 2:
#    assert len(spectrogram.shape) == 3
#    spectrogram = np.squeeze(spectrogram, axis=-1)
#  # Convert the frequencies to log scale and transpose, so that the time is
#  # represented on the x-axis (columns).
#  # Add an epsilon to avoid taking a log of zero.
#  log_spec = np.log(spectrogram.T + np.finfo(float).eps)
#  height = log_spec.shape[0]
#  width = log_spec.shape[1]
#  X = np.linspace(0, np.size(spectrogram), num=width, dtype=int)
#  Y = range(height)
#  ax.pcolormesh(X, Y, log_spec)
#
#fig, axes = plt.subplots(2, figsize=(12, 8))
#timescale = np.arange(waveform.shape[0])
#axes[0].plot(timescale, waveform.numpy())
#axes[0].set_title('Waveform')
#axes[0].set_xlim([0, 16000])
#plot_spectrogram(spectrogram.numpy(), axes[1])
#axes[1].set_title('Spectrogram')
#plt.suptitle(label.title())
##plt.show()
##plt.savefig("waveforms.png")

#Convert audio data sets to spectrogram data sets
def make_spec_ds(ds):
  return ds.map(
      map_func=lambda audio,label: (get_spectrogram(audio), label),
      num_parallel_calls=tf.data.AUTOTUNE)
train_spectrogram_ds = make_spec_ds(train_ds)
val_spectrogram_ds = make_spec_ds(val_ds)
test_spectrogram_ds = make_spec_ds(test_ds)

##Display some of the converted spectrogram's
for example_spectrograms, example_spect_labels in train_spectrogram_ds.take(1):
  break
#rows = 3
#cols = 3
#n = rows*cols
#fig, axes = plt.subplots(rows, cols, figsize=(16, 9))
#for i in range(n):
#    r = i // cols
#    c = i % cols
#    ax = axes[r][c]
#    plot_spectrogram(example_spectrograms[i].numpy(), ax)
#    ax.set_title(label_names[example_spect_labels[i].numpy()])
#plt.show()


#Training data needs to be shuffled because it can be in a certain order or have a bias
#Shuffling all the data around can remove an order/bias
#10000 is the size of the shuffle buffer, the buffer gets filled with 10000 elements and these get shuffled
#They got written back and the next buffer is filled, bigger buffers get better shuffling but eat up memory
#Also shuffle works per epoch (one training pass of all data through the network)
#So each training time the network sees the training data in a different order
#As soon as data got processed for the first time (like creating the spectrogram) it is hold in cache (ram)
#Prefetch lets the CPU get the next batch of data while the GPU is training
train_spectrogram_ds = train_spectrogram_ds.cache().shuffle(10000).prefetch(tf.data.AUTOTUNE)
val_spectrogram_ds   = val_spectrogram_ds.cache().prefetch(tf.data.AUTOTUNE)
test_spectrogram_ds  = test_spectrogram_ds.cache().prefetch(tf.data.AUTOTUNE)

#Define the structure of the network
#example_spectrograms.shape includes the batch size as first element
#We remove it because layers.Input(shape=input_shape), needs the shape without the batch size
input_shape = example_spectrograms.shape[1:]
# Instantiate the `tf.keras.layers.Normalization` layer.
#Normalization will make all data roughly equal and arrange them around 0
#so less extreme values, so all values fit roughly the same scope
#Z-Score Standardization -> (input - mean) / deviation <- centers
norm_layer = layers.Normalization()
# Fit the state of the layer to the spectrograms
# with `Normalization.adapt`.
#For this the normalization layer must compute its mean and std deviation
#It does this by iterating over all the training dara once
norm_layer.adapt(data=train_spectrogram_ds.map(map_func=lambda spec, label: spec))

model = models.Sequential([
    #This is the shape of the incoming data
    layers.Input(shape=input_shape),
    # Downsample the input.
    #Scale down the image, from (124, 129, 1), to (32, 32, 1) (pixel)
    #This shouldn't bee too small to not lose the meaning of the data
    #And it shouldn't be too high to not increase training time by too much
    layers.Resizing(32, 32),
    # Normalize.
    norm_layer,
    #Actual patter detection
    #kernel = filter
    #Kernel will be a 3x3 pixel matrix sliding over the input
    #Each of the 3x3 fields is multiplied with a weight and all 9pixels are summed up at the end
    #This is used to detect small 3x3 patterns
    #This is done with 32 individual kernels
    #So 32 kernels slide over the complete input and are training their weights independently
    layers.Conv2D(32, 3, activation='relu'),
    #Second layer for detecting more abstract/"upper" pattern
    #This is training on the "found 3x3 patterns" of the first layer
    layers.Conv2D(64, 3, activation='relu'),
    #Splits up its input into 2x2(default value) fields and keeps only the highest of these 4 values
    #reduces overfitting, reduces spacial size (needs less gpu resources)
    #makes network more resilient against small position shifts of patterns
    layers.MaxPooling2D(),
    #Randomly set 25% of the data to 0
    #Helps to prevent overfitting
    #by stopping the network from learning small details instead of more abstract patterns
    #Only used during training, not during inference
    layers.Dropout(0.25),
    #Converts the multidimensional tensor to one dimension (basically an array)
    layers.Flatten(),
    #Compress all inputs into 128 outputs
    #So 128 neurons, each connected to all neurons of the above Flatten layer
    #Helps to make sense of all the data at once
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    #Reduce the size again to the desired outputs
    layers.Dense(len(label_names)),
])
#Print model architecture table
model.summary()

model.compile(
    #Use the Adam optimizer during training to adjust weights
    #Adam uses a self calculated step size per weight and gradial decent
    optimizer=tf.keras.optimizers.Adam(),
    #Specify a function to compute how wrong the network performed (compute the loss)
    #from_logits=True tells the loss func to convert the output values (logits) of the network to probabilities,
    #this is just to avoid rounding errors, giving the last layer an activation func would also work
    #The loss is used by the optimizer (Adam) for choosing on how to tune weights
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    #The accuracy metric is just used to represent how well the network works in %
    #It's just for human interpretation and is not used internally by the optimizer or other stuff
    metrics=['accuracy'],
)

#Actual training
history = model.fit(
    #Data used for training
    train_spectrogram_ds,
    #Data used for monitoring the model performance during training
    validation_data=val_spectrogram_ds,
    #Number of training cycles on the complete training data
    epochs=10,
    #Will stop training if performance doesn't improve
    #patience=2 waits 2 epochs before stopping the training if performance doesn't improve
    callbacks=tf.keras.callbacks.EarlyStopping(verbose=1, patience=2),
)


#Plot loss and val_loss
#metrics = history.history
#plt.figure(figsize=(16,6))
#plt.subplot(1,2,1)
#plt.plot(history.epoch, metrics['loss'], metrics['val_loss'])
#plt.legend(['loss', 'val_loss'])
#plt.ylim([0, max(plt.ylim())])
#plt.xlabel('Epoch')
#plt.ylabel('Loss [CrossEntropy]')
#plt.subplot(1,2,2)
#plt.plot(history.epoch, 100*np.array(metrics['accuracy']), 100*np.array(metrics['val_accuracy']))
#plt.legend(['accuracy', 'val_accuracy'])
#plt.ylim([0, 100])
#plt.xlabel('Epoch')
#plt.ylabel('Accuracy [%]')
#plt.show()

#Run model on the test ds to test its performance
print("Evaluate on test ds:")
model.evaluate(test_spectrogram_ds, return_dict=True)

#Confusion matrix
y_pred = model.predict(test_spectrogram_ds)
y_pred = tf.argmax(y_pred, axis=1)
y_true = tf.concat(list(test_spectrogram_ds.map(lambda s,lab: lab)), axis=0)
confusion_mtx = tf.math.confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(confusion_mtx,
            xticklabels=label_names,
            yticklabels=label_names,
            annot=True, fmt='g')
plt.xlabel('Prediction')
plt.ylabel('Label')
plt.show()

model.save("./my_model.keras", True, True)















