#!/usr/bin/env python3
import os
import glob
import argparse
import random
import time
import numpy as np

import captcha.image
import preprocess


def load_alphabet(symbols_path: str) -> str:
    with open(symbols_path, "r") as f:
        s = f.readline().strip()
    return s


def list_fonts(fonts_dir: str):
    """Returns (font_paths, font_keys) sorted; key is filename without extension."""
    paths = sorted(glob.glob(os.path.join(fonts_dir, "*")))
    if not paths:
        raise SystemExit(f"No font files found in: {fonts_dir}")
    keys = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    return paths, keys


def ensure_dir(d: str):
    os.makedirs(d, exist_ok=True)


def encode_label_dense_ctc(s: str, char_to_idx: dict, max_len: int):
    """
    Dense int labels for CTC with -1 padding.
    Returns (arr, true_len)
    """
    arr = np.full((max_len,), -1, dtype=np.int32)
    n = min(len(s), max_len)
    for i in range(n):
        arr[i] = char_to_idx[s[i]]
    return arr, n


def preprocess_to_nchw1(img_rgb):
    proc = preprocess.process_image(img_rgb)
    proc = np.asarray(proc, dtype=np.float32)
    return proc


def save_fonts_txt(output_dir: str, font_paths):
    with open(os.path.join(output_dir, "fonts.txt"), "w") as f:
        for fp in font_paths:
            f.write(fp + "\n")


def generate_fontcls_split(
    output_dir,
    count,
    img_w,
    img_h,
    alphabet,
    font_paths,
    min_len,
    max_len,
    progress_every=1000,
):
    ensure_dir(output_dir)
    K = len(font_paths)
    X_mem = None
    Y = np.zeros((count, K), dtype=np.uint8)

    print(f"[fontcls] Generating {count} samples → {output_dir}")
    for i in range(count):
        if i % progress_every == 0 or i == count - 1:
            print(f"  {i + 1}/{count}")
        L = random.randint(min_len, max_len)
        text = "".join(random.choice(alphabet) for _ in range(L))
        # choose font randomly
        f_idx = random.randrange(K)
        gen = captcha.image.ImageCaptcha(
            width=img_w, height=img_h, fonts=[font_paths[f_idx]]
        )
        img = np.array(gen.generate_image(text))
        proc = preprocess_to_nchw1(img)
        if X_mem is None:
            X_mem = np.lib.format.open_memmap(
                os.path.join(output_dir, "X.npy"),
                mode="w+",
                dtype=np.float32,
                shape=(count,) + proc.shape,
            )
        X_mem[i] = proc
        Y[i, f_idx] = 1
    if X_mem is None:
        X_mem = np.lib.format.open_memmap(
            os.path.join(output_dir, "X.npy"),
            mode="w+",
            dtype=np.float32,
            shape=(count, 1, 1, 1),
        )
    X_mem.flush()
    del X_mem
    np.save(os.path.join(output_dir, "Y_font.npy"), Y)
    save_fonts_txt(output_dir, font_paths)
    print("[fontcls] Saved: X.npy, Y_font.npy, fonts.txt")


def generate_ocr_split_for_font(
    output_dir,
    count,
    img_w,
    img_h,
    alphabet,
    font_path,
    max_label_len,
    min_len,
    max_len,
    progress_every=1000,
):
    ensure_dir(output_dir)
    char_to_idx = {ch: i for i, ch in enumerate(alphabet)}
    X_mem = None
    Y_seq = np.empty((count, max_label_len), dtype=np.int32)
    Y_len = np.empty((count, 1), dtype=np.int32)

    gen = captcha.image.ImageCaptcha(width=img_w, height=img_h, fonts=[font_path])

    print(
        f"[ocr] Generating {count} samples for font: {os.path.basename(font_path)} → {output_dir}"
    )
    for i in range(count):
        if i % progress_every == 0 or i == count - 1:
            print(f"  {i + 1}/{count}")
        L = random.randint(min_len, max_len)
        text = "".join(random.choice(alphabet) for _ in range(L))

        img = np.array(gen.generate_image(text))
        proc = preprocess_to_nchw1(img)
        if X_mem is None:
            X_mem = np.lib.format.open_memmap(
                os.path.join(output_dir, "X.npy"),
                mode="w+",
                dtype=np.float32,
                shape=(count,) + proc.shape,
            )
        X_mem[i] = proc

        dense, true_len = encode_label_dense_ctc(text, char_to_idx, max_label_len)
        Y_seq[i] = dense
        Y_len[i, 0] = true_len

    if X_mem is None:
        X_mem = np.lib.format.open_memmap(
            os.path.join(output_dir, "X.npy"),
            mode="w+",
            dtype=np.float32,
            shape=(count, 1, 1, 1),
        )
    X_mem.flush()
    del X_mem
    np.save(os.path.join(output_dir, "Y_seq.npy"), Y_seq)
    np.save(os.path.join(output_dir, "Y_len.npy"), Y_len)
    with open(os.path.join(output_dir, "alphabet.txt"), "w") as f:
        f.write(alphabet + "\n")
    print("[ocr] Saved: X.npy, Y_seq.npy, Y_len.npy, alphabet.txt")



def main():
    ap = argparse.ArgumentParser()
    # core
    ap.add_argument(
        "--output-root",
        required=True,
        help="Root dir where /fontcls and /ocr will be created",
    )
    ap.add_argument(
        "--symbols",
        required=True,
        help="File with alphabet on first line (may include $; we strip it)",
    )
    ap.add_argument("--fonts", required=True, help="Directory with font files")
    ap.add_argument(
        "--width",
        type=int,
        required=True,
        help="Captcha generator width (before preprocess)",
    )
    ap.add_argument(
        "--height",
        type=int,
        required=True,
        help="Captcha generator height (before preprocess)",
    )
    ap.add_argument("--min-length", type=int, required=True)
    ap.add_argument("--max-length", type=int, required=True)
    ap.add_argument(
        "--max-label-len",
        type=int,
        default=12,
        help="Max label length for OCR dense labels",
    )
    # dataset sizes
    ap.add_argument("--fontcls-train-count", type=int, default=50000)
    ap.add_argument("--fontcls-val-count", type=int, default=5000)
    ap.add_argument(
        "--ocr-train-count", type=int, default=100000, help="Per-font training samples"
    )
    ap.add_argument(
        "--ocr-val-count", type=int, default=10000, help="Per-font validation samples"
    )
    # misc
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    ALPHABET = load_alphabet(args.symbols)
    print(f"Alphabet (len={len(ALPHABET)}): {ALPHABET}")

    font_paths, font_keys = list_fonts(args.fonts)
    print(f"Found {len(font_paths)} fonts:")
    for k, p in zip(font_keys, font_paths):
        print(f"  - {k}: {p}")

    root = args.output_root
    fontcls_train_dir = os.path.join(root, "fontcls", "train")
    fontcls_val_dir = os.path.join(root, "fontcls", "validate")

    generate_fontcls_split(
        output_dir=fontcls_train_dir,
        count=args.fontcls_train_count,
        img_w=args.width,
        img_h=args.height,
        alphabet=ALPHABET,
        font_paths=font_paths,
        min_len=args.min_length,
        max_len=args.max_length,
    )
    generate_fontcls_split(
        output_dir=fontcls_val_dir,
        count=args.fontcls_val_count,
        img_w=args.width,
        img_h=args.height,
        alphabet=ALPHABET,
        font_paths=font_paths,
        min_len=args.min_length,
        max_len=args.max_length,
    )

    for fp, fk in zip(font_paths, font_keys):
        ocr_train_dir = os.path.join(root, "ocr", fk, "train")
        ocr_val_dir = os.path.join(root, "ocr", fk, "validate")

        generate_ocr_split_for_font(
            output_dir=ocr_train_dir,
            count=args.ocr_train_count,
            img_w=args.width,
            img_h=args.height,
            alphabet=ALPHABET,
            font_path=fp,
            max_label_len=args.max_label_len,
            min_len=args.min_length,
            max_len=args.max_length,
        )
        generate_ocr_split_for_font(
            output_dir=ocr_val_dir,
            count=args.ocr_val_count,
            img_w=args.width,
            img_h=args.height,
            alphabet=ALPHABET,
            font_path=fp,
            max_label_len=args.max_label_len,
            min_len=args.min_length,
            max_len=args.max_length,
        )

    print("\nAll datasets generated successfully.")


if __name__ == "__main__":
    t0 = time.time()
    main()
    with open('time-generate.txt', 'w') as f:
        print(f"\nTotal time: {time.time() - t0:.2f}s", file=f)
