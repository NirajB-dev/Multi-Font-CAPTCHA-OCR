import cv2 as cv
import argparse
import numpy as np
import glob


# returns binary image
def process_image(img):
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    mean = gray.mean()
    binary = cv.threshold(gray, mean, 255, cv.THRESH_BINARY_INV)[1]
    # binary = cv.threshold(gray, 0, 255,cv.THRESH_BINARY_INV | cv.THRESH_OTSU)[1]
    output = cv.connectedComponentsWithStats(binary, 4, cv.CV_32S)
    (numLabels, labels, stats, _) = output
    mask = np.zeros(gray.shape, dtype="uint8")
    for i in range(1, numLabels):
        w = stats[i, cv.CC_STAT_WIDTH]
        h = stats[i, cv.CC_STAT_HEIGHT]
        keepWidth = w > 10
        keepHeight = h > 10
        if all((keepWidth, keepHeight)):
            componentMask = (labels == i).astype("uint8") * 255
            mask = cv.bitwise_or(mask, componentMask)
    # need the channel dimension for CNN
    small = cv.resize(mask, (128, 64), interpolation=cv.INTER_NEAREST)
    return small.reshape((64, 128, 1)).astype(np.float32) / 255.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    args = parser.parse_args()
    # light foreground images/0bed6911ec0de3f684394da8d82c0f46943f85ed.png
    # cv2.imshow('raw', img)
    files = list(glob.iglob("images/*.png"))
    for file in files:
        img = cv.imread(file)
        cv.imshow("img", process_image(img))
        cv.waitKey(0)


if __name__ == "__main__":
    main()
