from PIL import Image
import argparse
import glob

parser = argparse.ArgumentParser()
parser.add_argument("image_directory")
parser.add_argument("output_file")
args = parser.parse_args()
with open(args.output_file, "w") as output_file:
    files = list(glob.iglob(args.image_directory + "/*.png"))
    idx = 0
    labels = []
    while idx < len(files):
        file = files[idx]
        with Image.open(file) as img:
            img.show()
            label = input(f"Solution ({idx}/{len(files)}): ")
            if label == "back":
                if len(labels) > 0:
                    labels.pop()
                idx -= 1
                continue
            if label == "skip":
                idx += 1
                continue
            if label == "done":
                break
            labels.append(f"{file},{label}\n")
            idx += 1
    output_file.writelines(labels)
