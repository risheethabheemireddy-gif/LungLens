"""Convert the two Keras models to TFLite for low-memory web hosting."""
from pathlib import Path
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
for name in ("chest_gate", "mobilenetv2_pooled"):
    model = tf.keras.models.load_model(ROOT / f"{name}.keras", compile=False)
    # training=False leaves the random augmentation layers out of the graph
    run = tf.function(lambda x: model(x, training=False))
    graph = run.get_concrete_function(tf.TensorSpec((1, *model.input_shape[1:]), tf.float32))
    data = tf.lite.TFLiteConverter.from_concrete_functions([graph], model).convert()
    (ROOT / f"{name}.tflite").write_bytes(data)
    print(name, len(data))
