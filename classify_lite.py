#!/usr/bin/env python3
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

import argparse
import os
import time
import numpy as np
import cv2
import preprocess
from tflite_runtime.interpreter import Interpreter


def load_alphabet(path):
    with open(path, "r") as f:
        return f.readline().strip()


def load_font_keys(path):
    with open(path, "r") as f:
        lines = [line.strip() for line in f if line.strip()]
    return [os.path.splitext(os.path.basename(p))[0] for p in lines]


def preprocess_image(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    arr = preprocess.process_image(rgb)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[..., np.newaxis]
    return arr[np.newaxis, ...]


def ctc_greedy_decode(logits, alphabet):
    blank = len(alphabet)
    pred = np.argmax(logits, axis=-1)
    seq = []
    prev = blank
    for k in pred:
        if k != blank and k != prev:
            seq.append(alphabet[k])
        prev = k
    return "".join(seq)


class LiteModel:
    def __init__(self, path):
        self.interpreter = Interpreter(model_path=path)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

    def infer(self, array):
        detail = self.input_details[0]
        if list(detail["shape"]) != list(array.shape):
            self.interpreter.resize_tensor_input(detail["index"], array.shape, strict=True)
            self.interpreter.allocate_tensors()
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            detail = self.input_details[0]
        tensor = self._quantize(array, detail)
        self.interpreter.set_tensor(detail["index"], tensor)
        self.interpreter.invoke()
        out_detail = self.output_details[0]
        output = self.interpreter.get_tensor(out_detail["index"])
        return self._dequantize(output, out_detail)

    def _quantize(self, array, detail):
        scale, zero = detail.get("quantization", (0.0, 0))
        if scale:
            return (array / scale + zero).astype(detail["dtype"])
        return array.astype(detail["dtype"])

    def _dequantize(self, array, detail):
        scale, zero = detail.get("quantization", (0.0, 0))
        if scale:
            return (array.astype(np.float32) - zero) * scale
        return array


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--font-model", required=True)
    ap.add_argument("--ocr-models-dir", required=True)
    ap.add_argument("--fonts-list", required=True)
    ap.add_argument("--captcha-dir", required=True)
    ap.add_argument("--symbols", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--username", required=True)
    ap.add_argument("--batch-size", type=int, default=1)
    args = ap.parse_args()

    alphabet = load_alphabet(args.symbols)
    font_keys = load_font_keys(args.fonts_list)
    font_model = LiteModel(args.font_model)
    ocr_cache = {}

    def get_ocr_model(key):
        if key not in ocr_cache:
            path = os.path.join(args.ocr_models_dir, f"ocr_{key}.tflite")
            if not os.path.exists(path):
                raise FileNotFoundError(path)
            ocr_cache[key] = LiteModel(path)
        return ocr_cache[key]

    files = sorted(os.listdir(args.captcha_dir))
    with open(args.output, "w") as out:
        out.write(f"{args.username}\n")
        for idx, name in enumerate(files, start=1):
            path = os.path.join(args.captcha_dir, name)
            image = preprocess_image(path)
            font_logits = font_model.infer(image)
            font_idx = int(np.argmax(font_logits, axis=1)[0])
            font_key = font_keys[font_idx]
            ocr_model = get_ocr_model(font_key)
            logits = ocr_model.infer(image)[0]
            label = ctc_greedy_decode(logits, alphabet)
            out.write(f"{name},{label}\n")
            print(f"Processed {idx}/{len(files)}")


if __name__ == "__main__":
    start = time.time()
    main()
    with open('time-classify-lite.txt', 'w') as f:
        print(f"Classifying took: {time.time() - start:.2f}s", file=f)
