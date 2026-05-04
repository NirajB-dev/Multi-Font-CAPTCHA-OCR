import argparse
import os
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import tensorflow as tf
import tensorflow.keras as keras

keras.mixed_precision.set_global_policy("float32")


@keras.utils.register_keras_serializable()
def reduce_mean_height(t):
    return tf.reduce_mean(t, axis=1)


@keras.utils.register_keras_serializable()
class CTCLossLayer(keras.layers.Layer):
    def __init__(self, blank_index, **kwargs):
        super().__init__(**kwargs)
        self.blank_index = blank_index

    def call(self, inputs):
        y_true_dense, y_pred_logits, y_true_len, y_pred_len = inputs
        y_pred_tm = tf.transpose(y_pred_logits, [1, 0, 2])
        label_len = tf.cast(tf.squeeze(y_true_len, axis=-1), tf.int32)
        logit_len = tf.cast(tf.squeeze(y_pred_len, axis=-1), tf.int32)
        loss = tf.nn.ctc_loss(
            labels=y_true_dense,
            logits=y_pred_tm,
            label_length=label_len,
            logit_length=logit_len,
            logits_time_major=True,
            blank_index=self.blank_index,
        )
        self.add_loss(tf.reduce_mean(loss))
        return y_pred_logits

    def get_config(self):
        cfg = super().get_config()
        cfg["blank_index"] = self.blank_index
        return cfg


def _float32_clone(layer):
    # need to unroll and use single matrix op to avoid bringing in tensorflow select dependency
    config = layer.get_config()
    if "dtype" in config:
        config["dtype"] = "float32"
    policy = config.get("policy")
    if isinstance(policy, dict):
        policy["name"] = "float32"
    if isinstance(layer, keras.layers.LSTM):
        config["unroll"] = True
        config["implementation"] = 2
    if isinstance(layer, keras.layers.Bidirectional):
        inner = config.get("layer")
        backward = config.get("backward_layer")
        if isinstance(inner, dict):
            inner_conf = inner.get("config", {})
            inner_conf["unroll"] = True
            inner_conf["implementation"] = 2
            inner_conf["dtype"] = "float32"
        if isinstance(backward, dict):
            back_conf = backward.get("config", {})
            back_conf["unroll"] = True
            back_conf["implementation"] = 2
            back_conf["dtype"] = "float32"
    return layer.__class__.from_config(config)


def convert_model(src, dst):
    # had some issues with mixed float 16 training when converting to
    # tflite. force f32 here
    base = keras.models.load_model(src, compile=False, safe_mode=False)
    float_model = keras.models.clone_model(base, clone_function=_float32_clone)
    float_weights = [np.asarray(w, dtype=np.float32) for w in base.get_weights()]
    float_model.set_weights(float_weights)
    converter = tf.lite.TFLiteConverter.from_keras_model(float_model)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    converter.unroll_loops = True
    tflite_bytes = converter.convert()
    with open(dst, "wb") as f:
        f.write(tflite_bytes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--font-model", required=True)
    parser.add_argument("--ocr-models-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    font_dst = os.path.join(args.output_dir, "font_classifier.tflite")
    convert_model(args.font_model, font_dst)
    for name in sorted(os.listdir(args.ocr_models_dir)):
        if not name.endswith(".keras"):
            continue
        src = os.path.join(args.ocr_models_dir, name)
        dst = os.path.join(
            args.output_dir, os.path.splitext(name)[0] + ".tflite"
        )
        convert_model(src, dst)


if __name__ == "__main__":
    start = time.time()
    main()
    with open('time-convert-model.txt', 'w') as f:
        print(f"conversion time: {time.time() - start}", file=f)
