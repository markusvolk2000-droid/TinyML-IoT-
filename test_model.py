import tensorflow as tf
import numpy as np

interpreter = tf.lite.Interpreter(model_path="output/model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Тестовые данные
test_cases = [
    [0.9, 0.8, 0.1, 0.2],  # Должно быть 1 (сумма первых > суммы вторых)
    [0.1, 0.2, 0.9, 0.8],  # Должно быть 0
    [0.5, 0.5, 0.5, 0.5],  # Неопределённый случай
]

print("Тестирование модели:")
for i, sample in enumerate(test_cases):
    input_data = np.array([sample], dtype=np.float32)
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])[0][0]
    expected = 1 if sample[0] + sample[1] > sample[2] + sample[3] else 0
    predicted = 1 if output > 0.5 else 0
    status = "Excellent" if predicted == expected else "Mistake"
    print(f"{status} Test {i+1}: {output:.4f} | Predicted: {predicted} | Expected: {expected}")