import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout

# ── Dataset ──────────────────────────────────────────────────────────────────
# Download: https://github.com/attaullah/downsampled-plant-disease-dataset/releases/download/v1/plant64.npz
# Place plant64.npz in the project root before running.

data = np.load('plant64.npz')
X_train, y_train = data['train_images'], data['train_labels']
X_test,  y_test  = data['test_images'],  data['test_labels']

# Normalize
X_train = X_train.astype('float32') / 255.0
X_test  = X_test.astype('float32')  / 255.0

num_classes = len(np.unique(y_train))
y_train = to_categorical(y_train, num_classes)
y_test  = to_categorical(y_test,  num_classes)

print(f"Train: {X_train.shape} | Test: {X_test.shape} | Classes: {num_classes}")

# ── Model ─────────────────────────────────────────────────────────────────────
model = Sequential([
    Input(shape=X_train.shape[1:]),
    Conv2D(32,  (3, 3), activation='relu'),
    MaxPooling2D(2),
    Conv2D(64,  (3, 3), activation='relu'),
    MaxPooling2D(2),
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2),
    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# ── Training ──────────────────────────────────────────────────────────────────
history = model.fit(
    X_train, y_train,
    validation_split=0.1,
    epochs=1,
    batch_size=64
)

# ── Evaluation ────────────────────────────────────────────────────────────────
loss, acc = model.evaluate(X_test, y_test)
print(f"\nTest Accuracy: {acc * 100:.2f}%")

# ── Plots ─────────────────────────────────────────────────────────────────────
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'],     label='Train')
plt.plot(history.history['val_accuracy'], label='Val')
plt.title('Accuracy')
plt.xlabel('Epoch')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'],     label='Train')
plt.plot(history.history['val_loss'], label='Val')
plt.title('Loss')
plt.xlabel('Epoch')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('results/training_curves.png', dpi=150)
plt.show()
