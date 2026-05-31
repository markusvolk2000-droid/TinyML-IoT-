#include <Arduino.h>
#include <tensorflow/lite/micro/micro_mutable_op_resolver.h>
#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/schema/schema_generated.h>
#include "model_data.h"

constexpr int kTensorArenaSize = 2048;
uint8_t tensor_arena[kTensorArenaSize] __attribute__((aligned(16)));

tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input_tensor = nullptr;
TfLiteTensor* output_tensor = nullptr;

void setup() {
  Serial.begin(115200);
  delay(1000);

  static tflite::MicroMutableOpResolver<4> resolver;
  resolver.AddFullyConnected();
  resolver.AddRelu();
  resolver.AddLogistic();

  const tflite::Model* model = tflite::GetModel(g_model_tflite);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("❌ Schema version mismatch!");
    while(true);
  }

  static tflite::MicroInterpreter interp(model, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &interp;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("❌ Failed to allocate tensors!");
    while(true);
  }

  input_tensor = interpreter->input(0);
  output_tensor = interpreter->output(0);
  
  Serial.println("✅ TFLite Micro initialized!");
}

void loop() {
  float sample[4] = {0.8f, 0.2f, 0.1f, 0.9f};
  memcpy(input_tensor->data.f, sample, sizeof(sample));
  
  TfLiteStatus status = interpreter->Invoke();
  if (status == kTfLiteOk) {
    float pred = output_tensor->data.f[0];
    Serial.printf("📊 Prediction: %.4f | Class: %s\n", pred, pred > 0.5f ? "1" : "0");
  } else {
    Serial.println("⚠️ Inference failed!");
  }
  
  delay(1000);
}