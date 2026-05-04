# CS7NS1 Main Project 1 : Pi Group 10

Members:
- Niraj Bharambe, bharambn@tcd.ie,25334725, bharambn
- Rishi Manu, manur@tcd.ie, 21367337, manur


## Instructions
### 1. Pi: Get the CAPTCHA files
Do the following steps on the Pi, in the same directory as the source code (the one with this README).
```bash
# set up the environment
# remove old venv
rm -r venv
python3 -m venv venv
source venv/bin/activate
# need latest pip and wheel to compile numpy
pip install -U pip wheel setuptools
# verbose flag shows progress; opencv-python takes a while (over an hour) to compile on the Pi
pip install -vr pi-requirements.txt
# replace with your account name
python get-files.py <account name> images
```
Now you should have your CAPTCHA images in `images/`. This took ~35mins on the Pi for us.

### 2. Pi: Generate training data
We'll generate 50k training and 10k validation images for the font classifier and all five font models. This took ~70mins on the pi for us.

```bash
python generate.py   --output-root data   --symbols reduced_symbolset.txt  --fonts fonts   --width 192 --height 96   --min-length 1 --max-length 6   --max-label-len 12   --fontcls-train-count 50000 --fontcls-val-count 10000   --ocr-train-count 50000 --ocr-val-count 10000
# there should be 12G of training images
du -sh data
```

After this step, you should copy over the training data to your training machine (not the pi). If you were on the /users/ugrad directory (most likely your home directory), then it is already mapped to macneill so you can scp/rsync directly from macneill to your machine; otherwise you will need to first copy from the pi to macneill, then from macneill to your machine.

```bash
# your copy command could look like (replace with rsync for better performance)
scp -r manur@macneill.scss.tcd.ie:/users/ugrad/manur/cs7ns1/data data
```

### 3. Local: Train the model
All our timing information was based on training with a GPU (RTX3080) on WSL. `train-requirements-cpu.txt` should work on Mac and Windows but will train slower since it on CPU. `train-requirements-gpu.txt` supports CUDA and is GPU accelerated on WSL on windows. For MacOS, please install the correct version of tensorflow-metal.

```bash
# make the virtual environment like in step 1.
python3 -m venv venv
source venv/bin/activate
pip install -U pip wheel setuptools
# use train-requirements-gpu if CUDA on WSL
pip install -r train-requirements-cpu.txt

# train the font classifier ~3 mins
python train.py --task fontcls --train-dataset data/fontcls/train --validate-dataset data/fontcls/validate --symbols reduced_symbolset.txt --batch-size 128 --epochs 50 --output-model-name models/font_classifier
# train the font-specific models reduce or increase batch-size according to VRAM. ~175mins. Increase epochs for better model performance (beware of diminishing returns)
for fontdir in data/ocr/*;
do
    key=$(basename "$fontdir");
    python train.py --task ocr --train-dataset "$fontdir/train" --validate-dataset "$fontdir/validate" --symbols "fontdir/train/alphabet.txt" --batch-size 64 --epochs 35 --output-model-name "models/ocr_${key}";
done

# convert to tflite
python convert_model.py --font-model models/font_classifier.keras   --ocr-models-dir models   --output-dir models_tflite
```

Now, copy over the `models_tflite` (19M size) directory to the pi.

### 4. Pi: Classify the images
With the weights copied over now we use the `classify_lite.py` script to identify the CAPTCHA text. Make sure you are in the same virtual environment you used for step 1.

```bash
# run the tflite model and generate predictionslite.csv with the results. ~7mins
python classify_lite.py --font-model models_tflite/font_classifier.tflite --ocr-models-dir models_tflite/ --fonts-list data/fontcls/train/fonts.txt --captcha-dir images --symbols reduced_symbolset.txt --output predictionslite.csv --batch-size 64 --username <your username here>
```