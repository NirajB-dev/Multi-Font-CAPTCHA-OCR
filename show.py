import cv2
import glob
import preprocess

first = True
for line in glob.glob("images/*.png"):
    if first:
        first = False
        # continue
    # line = line.strip()
    # name = line.split(",")[0]
    img = cv2.imread(line)
    assert img is not None
    cv2.imshow("img", img)
    small = cv2.resize(img, (128, 64))
    cv2.imshow("small", small)
    cv2.imshow("pre", preprocess.process_image(small))
    # cv2.resize()
    cv2.waitKey(0)
