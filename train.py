import tensorflow as tf
from tensorflow.keras import layers, models

# -------- SETTINGS --------
img_size = 224
batch_size = 32

# -------- DATASET PATH --------
DATASET_PATH = "/Users/sanitham/Documents/dataset/imgs/train"

# -------- LOAD DATA --------
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(img_size, img_size),
    batch_size=batch_size
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(img_size, img_size),
    batch_size=batch_size
)

class_names = train_ds.class_names
print("Classes:", class_names)

# -------- NORMALIZATION --------
def normalize(img, label):
    return img / 255.0, label

train_ds = train_ds.map(normalize)
val_ds = val_ds.map(normalize)

# -------- OPTIMIZATION --------
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# -------- MODEL --------
model = models.Sequential([
    layers.Conv2D(32, 3, activation='relu', input_shape=(224,224,3)),
    layers.MaxPooling2D(),

    layers.Conv2D(64, 3, activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(128, 3, activation='relu'),
    layers.MaxPooling2D(),

    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),

    layers.Dense(len(class_names), activation='softmax')
])

# -------- COMPILE --------
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# -------- TRAIN --------
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=8
)

# -------- SAVE --------
model.save("driver_model.keras")

print("✅ Model trained and saved!")