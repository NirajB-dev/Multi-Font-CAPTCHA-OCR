#!/usr/bin/env python3
import os
import time
import argparse
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import tensorflow as tf
import tensorflow.keras as keras

for g in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(g, True)
tf.config.optimizer.set_jit(False)
keras.mixed_precision.set_global_policy("float32")


def create_font_classifier(input_shape, num_fonts):
    inp = keras.Input(shape=input_shape)
    x = inp
    # we've alread preprocessed every captcha to 128x64
    for filters in [32, 64, 128]:
        x = keras.layers.Conv2D(
            filters, 3, padding="same", kernel_initializer="he_uniform"
        )(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.Activation("relu")(x)
        x = keras.layers.MaxPooling2D(2)(x)
        x = keras.layers.Dropout(0.3)(x)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dense(128, activation="relu")(x)
    x = keras.layers.Dropout(0.3)(x)
    out = keras.layers.Dense(
        num_fonts, activation="softmax", dtype="float32", name="font"
    )(x)
    model = keras.Model(inp, out, name="font_classifier")
    model.compile(
        optimizer=keras.optimizers.Adam(5e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_cnn_backbone(inputs):
    x = inputs
    for filters in [32, 64, 128, 128]:
        x = keras.layers.Conv2D(
            filters, 3, padding="same", kernel_initializer="he_uniform"
        )(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.Activation("relu")(x)
        x = keras.layers.Conv2D(
            filters, 3, padding="same", kernel_initializer="he_uniform"
        )(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.Activation("relu")(x)
        x = keras.layers.MaxPooling2D(2)(x)
        x = keras.layers.Dropout(0.2)(x)
    return x


@keras.utils.register_keras_serializable()
def reduce_mean_height(t):
    return tf.reduce_mean(t, axis=1)


def cnn_to_sequence(x):
    return keras.layers.Lambda(reduce_mean_height, name="collapse_height")(x)


def sequence_head(x, num_classes):
    x = keras.layers.Bidirectional(
        keras.layers.LSTM(
            128,
            return_sequences=True,
            implementation=2,
        )
    )(x)
    x = keras.layers.Dense(256, activation="relu")(x)
    logits = keras.layers.Dense(num_classes, activation=None, name="logits")(
        x
    )
    return logits


@keras.utils.register_keras_serializable()
class CTCLossLayer(keras.layers.Layer):
    def __init__(self, blank_index, **kw):
        super().__init__(**kw)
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


def create_ctc_models(input_shape, num_symbols, max_label_len):
    num_classes = num_symbols + 1
    BLANK_INDEX = num_classes - 1

    img_in = keras.Input(shape=input_shape, name="image")
    feats = build_cnn_backbone(img_in)
    seq = cnn_to_sequence(feats)
    logits = sequence_head(seq, num_classes)

    logit_len = keras.layers.Lambda(
        lambda t: tf.fill([tf.shape(t)[0], 1], tf.shape(t)[1]), name="logit_len"
    )(logits)

    labels_in = keras.Input(shape=(max_label_len,), dtype="int32", name="labels")
    label_len_in = keras.Input(shape=(1,), dtype="int32", name="label_len")

    ctc_out = CTCLossLayer(BLANK_INDEX, name="ctc_loss")(
        [labels_in, logits, label_len_in, logit_len]
    )
    train_model = keras.Model(
        inputs=[img_in, labels_in, label_len_in], outputs=ctc_out, name="ctc_train"
    )
    train_model.compile(optimizer=keras.optimizers.Adam(5e-4))

    pred_model = keras.Model(inputs=img_in, outputs=logits, name="ctc_infer")
    return train_model, pred_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["fontcls", "ocr"], required=True)
    ap.add_argument("--train-dataset", type=str, required=True)
    ap.add_argument("--validate-dataset", type=str, required=True)
    ap.add_argument(
        "--symbols", type=str, required=True, help="symbol set file (one line)"
    )
    ap.add_argument("--batch-size", type=int, required=True)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--output-model-name", type=str, required=True)
    args = ap.parse_args()

    with open(args.symbols, "r") as f:
        ALPHABET = f.readline().strip()
    num_symbols = len(ALPHABET)

    X_train = np.load(os.path.join(args.train_dataset, "X.npy"), mmap_mode="r")
    X_val = np.load(os.path.join(args.validate_dataset, "X.npy"), mmap_mode="r")
    input_shape = X_train[0].shape

    if args.task == "fontcls":
        Y_train = np.load(os.path.join(args.train_dataset, "Y_font.npy"), mmap_mode="r")
        Y_val = np.load(
            os.path.join(args.validate_dataset, "Y_font.npy"), mmap_mode="r"
        )

        model = create_font_classifier(input_shape, num_fonts=Y_train.shape[1])
        model.summary()

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=5, restore_best_weights=True
            ),
            keras.callbacks.ModelCheckpoint(
                args.output_model_name + ".keras", save_best_only=True
            ),
        ]

        model.fit(
            X_train,
            Y_train,
            validation_data=(X_val, Y_val),
            batch_size=args.batch_size,
            epochs=args.epochs,
            shuffle=True,
            callbacks=callbacks,
            verbose=1,
        )

    else:
        Yseq_train = np.load(
            os.path.join(args.train_dataset, "Y_seq.npy"), mmap_mode="r"
        )
        Ylen_train = np.load(
            os.path.join(args.train_dataset, "Y_len.npy"), mmap_mode="r"
        )
        Yseq_val = np.load(
            os.path.join(args.validate_dataset, "Y_seq.npy"), mmap_mode="r"
        )
        Ylen_val = np.load(
            os.path.join(args.validate_dataset, "Y_len.npy"), mmap_mode="r"
        )

        max_label_len = Yseq_train.shape[1]
        train_model, pred_model = create_ctc_models(
            input_shape, num_symbols, max_label_len
        )
        pred_model.summary()

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=8, restore_best_weights=True
            ),
            keras.callbacks.ModelCheckpoint(
                args.output_model_name + ".keras", save_best_only=True
            ),
        ]

        # Keras will read the loss added by CTCLossLayer; we only pass the inputs
        train_model.fit(
            {"image": X_train, "labels": Yseq_train, "label_len": Ylen_train},
            y=None,
            validation_data=(
                {"image": X_val, "labels": Yseq_val, "label_len": Ylen_val},
                None,
            ),
            batch_size=args.batch_size,
            epochs=args.epochs,
            shuffle=True,
            callbacks=callbacks,
            verbose=1,
        )

        pred_model.save(args.output_model_name + ".keras")


if __name__ == "__main__":
    t0 = time.time()
    main()
    with open('time-train.txt', 'w') as f:
        print(f"Training took: {time.time() - t0:.2f}s", file=f)
