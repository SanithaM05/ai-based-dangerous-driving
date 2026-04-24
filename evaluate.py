import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# -------- LOAD MODEL --------
model = load_model("driver_model.keras")   # change if needed

# -------- LOAD TEST DATA --------
test_datagen = ImageDataGenerator(rescale=1./255)

test_generator = test_datagen.flow_from_directory(
    "dataset/imgs/test",   # make sure this folder has class folders
    target_size=(224,224),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

# -------- CHECK DATA --------
if test_generator.samples == 0:
    print("❌ ERROR: No images found in test folder!")
    print("👉 Fix: dataset/imgs/test/c0, c1, c2... must contain images")
    exit()

# -------- PREDICTION --------
print("\n🔄 Predicting...\n")

predictions = model.predict(test_generator)
y_pred = np.argmax(predictions, axis=1)
y_true = test_generator.classes

# -------- ACCURACY --------
accuracy = np.mean(y_pred == y_true)
print("\n✅ Accuracy:", round(accuracy * 100, 2), "%")

# -------- CONFUSION MATRIX --------
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(7,6))

class_names = list(test_generator.class_indices.keys())

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.savefig("confusion_matrix.png")   # ✅ for PPT
plt.show()

# -------- CLASSIFICATION REPORT --------
print("\n📊 Classification Report:\n")
print(classification_report(y_true, y_pred, target_names=class_names))

# -------- ACCURACY BAR GRAPH --------
plt.figure()

plt.bar(['Model Accuracy'], [accuracy * 100])

plt.ylabel('Accuracy (%)')
plt.title('Model Accuracy')

plt.savefig("accuracy_graph.png")   # ✅ for PPT
plt.show()