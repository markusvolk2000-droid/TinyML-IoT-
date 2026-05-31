import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# 1. Генерация синтетических данных
np.random.seed(42)
X_train = np.random.rand(1000, 4).astype(np.float32)
y_train = (X_train[:, 0] + X_train[:, 1] > X_train[:, 2] + X_train[:, 3]).astype(np.float32)

X_val = np.random.rand(200, 4).astype(np.float32)
y_val = (X_val[:, 0] + X_val[:, 1] > X_val[:, 2] + X_val[:, 3]).astype(np.float32)

# 2. Создание модели
model = models.Sequential([
    layers.Input(shape=(4,)),
    layers.Dense(16, activation='relu'),
    layers.Dense(8, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

# 3. Обучение
print("🚀 Начинаю обучение...")
model.fit(X_train, y_train, epochs=10, validation_data=(X_val, y_val), verbose=1)

# 4. Сохранение и конвертация
os.makedirs('output', exist_ok=True)

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open('output/model.tflite', 'wb') as f:
    f.write(tflite_model)

print("✅ Обучение завершено! Модель сохранена в output/model.tflite")