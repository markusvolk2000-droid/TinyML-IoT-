data = open('output/model.tflite', 'rb').read()
with open('firmware/model_data.h', 'w', encoding='utf-8') as f:
    f.write('#ifndef MODEL_DATA_H\n#define MODEL_DATA_H\n\n')
    f.write(f'unsigned char g_model_tflite[] = {{\n')
    for i, byte in enumerate(data):
        f.write(f'  0x{byte:02x}')
        if i < len(data) - 1:
            f.write(',')
        if (i + 1) % 12 == 0:
            f.write('\n')
    f.write('\n};\n\n')
    f.write(f'unsigned int g_model_tflite_len = {len(data)};\n')
    f.write('\n#endif // MODEL_DATA_H\n')
print('model_data.h создан!')
print(f'Размер модели: {len(data)} байт')