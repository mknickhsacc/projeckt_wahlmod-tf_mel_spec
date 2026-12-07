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
#seed = 42
#tf.random.set_seed(seed)
#np.random.seed(seed)

batch_size = 9

#Path to the exported mel data: [label name]/mel_buf[number]
data_dir_train = pathlib.Path('./export_tf')
data_dir_val = pathlib.Path('./export_val')

#Size of one mel_buf file
N_MELS = 40     #rows (mel filters)
N_FRAMES = 85   #columns (mel frames)

#Byte order of the floats exported by the esp32
#ESP32 is little endian -> '<f4', use '>f4' for big endian
FLOAT_DTYPE = np.dtype('<f4')

#Memory layout of the exported file
#True  -> float buf[N_MELS][N_FRAMES], all frames of mel filter 0 first, then filter 1, ...
#False -> float buf[N_FRAMES][N_MELS], all filters of frame 0 first, then frame 1, ...
FILE_IS_MEL_MAJOR = False

#Build an array of all file/dirnames in data_dir
commands = np.array(tf.io.gfile.listdir(str(data_dir_train)))
#Remove README/DS_Store from the array
commands = commands[(commands != 'README.md') & (commands != '.DS_Store')]
print('Commands:', commands)

#Every directory name is a label, sorted so the label index is always the same
label_names = np.sort(commands)
print("label names:", label_names)

#Read one mel_buf file and return it as array with shape (N_MELS, N_FRAMES)
def load_mel_file(path):
  data = np.fromfile(path, dtype=FLOAT_DTYPE)
  if data.size != N_MELS * N_FRAMES:
    raise ValueError(f'{path}: expected {N_MELS * N_FRAMES} floats, got {data.size}')
  if FILE_IS_MEL_MAJOR:
    return data.reshape(N_MELS, N_FRAMES)
  return data.reshape(N_FRAMES, N_MELS).T

#Load all files of all label directories, the label is the index in label_names
specs_train = []
labels_train = []
for label_idx, label_name in enumerate(label_names):
  for file in sorted((data_dir_train / label_name).glob('mel_buf*')):
    specs_train.append(load_mel_file(file))
    labels_train.append(label_idx)

specs_val = []
labels_val = []
for label_idx, label_name in enumerate(label_names):
  for file in sorted((data_dir_val / label_name).glob('mel_buf*')):
    specs_val.append(load_mel_file(file))
    labels_val.append(label_idx)

#Same layout as the old spectrograms: (samples, time, frequency, channels)
#(N, 40, 85) -> (N, 85, 40) -> (N, 85, 40, 1)
specs_train = np.stack(specs_train).astype(np.float32)
specs_train = np.transpose(specs_train, (0, 2, 1))[..., np.newaxis]
labels_train = np.array(labels_train, dtype=np.int32)

specs_val = np.stack(specs_val).astype(np.float32)
specs_val = np.transpose(specs_val, (0, 2, 1))[..., np.newaxis]
labels_val = np.array(labels_train, dtype=np.int32)

print('Loaded samples:', specs_train.shape[0])

#Shuffle once with a fixed seed (not per epoch), so the split is always the same
ds_train = tf.data.Dataset.from_tensor_slices((specs_train, labels_train))
ds_train = ds_train.shuffle(len(labels_train), seed=0, reshuffle_each_iteration=False)

ds_val = tf.data.Dataset.from_tensor_slices((specs_train, labels_train))
ds_val = ds_val.shuffle(len(labels_train), seed=0, reshuffle_each_iteration=False)

#Make batches from the ds
train_spectrogram_ds = ds_train.batch(batch_size)
val_spectrogram_ds = ds_val.batch(batch_size)

#Split the validation dataset again (50/50) to get a separate test dataset
test_spectrogram_ds = val_spectrogram_ds.shard(num_shards=2, index=0)
val_spectrogram_ds = val_spectrogram_ds.shard(num_shards=2, index=1)

###Plot the spectrogram
def plot_spectrogram(spectrogram, ax):
  if len(spectrogram.shape) > 2:
    assert len(spectrogram.shape) == 3
    spectrogram = np.squeeze(spectrogram, axis=-1)
  img = spectrogram.T          # (mel, time)
  height, width = img.shape
  X = np.arange(width)
  Y = np.arange(height)
  ax.pcolormesh(X, Y, img, shading='auto')
#
##Display some of the converted spectrogram's
for example_spectrograms, example_spect_labels in train_spectrogram_ds.take(1):
  break
rows = 3
cols = 3
n = rows*cols
fig, axes = plt.subplots(rows, cols, figsize=(16, 9))
for i in range(n):
    r = i // cols
    c = i % cols
    ax = axes[r][c]
    plot_spectrogram(example_spectrograms[i].numpy(), ax)
    ax.set_title(label_names[example_spect_labels[i].numpy()])
plt.show()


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
    #layers.Resizing(20, 40),
    # Normalize.
    norm_layer,
    #Actual patter detection
    #kernel = filter
    #Kernel will be a 3x3 pixel matrix sliding over the input
    #Each of the 3x3 fields is multiplied with a weight and all 9pixels are summed up at the end
    #This is used to detect small 3x3 patterns
    #This is done with 32 individual kernels
    #So 32 kernels slide over the complete input and are training their weights independently
    layers.Conv2D(4, 3, activation='relu'),
    #Second layer for detecting more abstract/"upper" pattern
    #This is training on the "found 3x3 patterns" of the first layer
    layers.Conv2D(8, 3, activation='relu'),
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
    epochs=12,
    #Will stop training if performance doesn't improve
    #patience=2 waits 2 epochs before stopping the training if performance doesn't improve
    callbacks=tf.keras.callbacks.EarlyStopping(verbose=1, patience=4, restore_best_weights=True),
)


#Plot loss and val_loss
metrics = history.history
plt.figure(figsize=(16,6))
plt.subplot(1,2,1)
plt.plot(history.epoch, metrics['loss'], metrics['val_loss'])
plt.legend(['loss', 'val_loss'])
plt.ylim([0, max(plt.ylim())])
plt.xlabel('Epoch')
plt.ylabel('Loss [CrossEntropy]')
plt.subplot(1,2,2)
plt.plot(history.epoch, 100*np.array(metrics['accuracy']), 100*np.array(metrics['val_accuracy']))
plt.legend(['accuracy', 'val_accuracy'])
plt.ylim([0, 100])
plt.xlabel('Epoch')
plt.ylabel('Accuracy [%]')
plt.show()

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



#Export to tflite model
tfl_mod = tf.lite.TFLiteConverter.from_keras_model(model).convert()
with open("./my_model.tflite", "wb") as f:
    f.write(tfl_mod)










