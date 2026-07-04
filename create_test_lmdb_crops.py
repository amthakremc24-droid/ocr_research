
import os
import json
import lmdb
import cv2
import numpy as np


# -------------------------
# PATHS
# -------------------------
input_path = "/home/mca/anushri_research_paper/project/gnhk_dataset/train_data/train"

output_path = "/home/mca/anushri_research_paper/project/recognition/gnhk_lmdb/train"


# -------------------------
# CREATE OUTPUT
# -------------------------
os.makedirs(output_path, exist_ok=True)

env = lmdb.open(
    output_path,
    map_size=1099511627776
)

cache = {}

count = 1


# -------------------------
# GET JSON FILES
# -------------------------
json_files = sorted([
    f for f in os.listdir(input_path)
    if f.endswith(".json")
])

print(f"Found {len(json_files)} json files")


# -------------------------
# LOOP
# -------------------------
for json_name in json_files:

    json_path = os.path.join(
        input_path,
        json_name
    )

    image_name = json_name.replace(
        ".json",
        ".jpg"
    )

    image_path = os.path.join(
        input_path,
        image_name
    )

    # -------------------------
    # LOAD IMAGE
    # -------------------------
    image = cv2.imread(image_path)

    if image is None:

        print(f"Cannot read: {image_path}")

        continue

    h, w = image.shape[:2]

    # -------------------------
    # LOAD JSON
    # -------------------------
    with open(
        json_path,
        "r",
        encoding="utf-8"
    ) as f:

        data = json.load(f)

    # -------------------------
    # WORD LOOP
    # -------------------------
    for item in data:

        try:

            text = item["text"]

            poly = item["polygon"]

            xs = [
                poly["x0"],
                poly["x1"],
                poly["x2"],
                poly["x3"]
            ]

            ys = [
                poly["y0"],
                poly["y1"],
                poly["y2"],
                poly["y3"]
            ]

            x_min = max(0, int(min(xs)))
            x_max = min(w, int(max(xs)))

            y_min = max(0, int(min(ys)))
            y_max = min(h, int(max(ys)))

            # -------------------------
            # CROP WORD
            # -------------------------
            crop = image[
                y_min:y_max,
                x_min:x_max
            ]

            if crop.size == 0:
                continue

            # -------------------------
            # ENCODE IMAGE
            # -------------------------
            success, encoded = cv2.imencode(
                ".jpg",
                crop
            )

            if not success:
                continue

            image_bin = encoded.tobytes()

            # -------------------------
            # LMDB KEYS
            # -------------------------
            image_key = f'image-{count:09d}'.encode()

            label_key = f'label-{count:09d}'.encode()

            cache[image_key] = image_bin

            cache[label_key] = text.encode()

            # -------------------------
            # WRITE CACHE
            # -------------------------
            if count % 1000 == 0:

                with env.begin(write=True) as txn:

                    for k, v in cache.items():

                        txn.put(k, v)

                cache = {}

                print(f"Written {count}")

            count += 1

        except Exception as e:

            print(e)

            continue


# -------------------------
# FINAL WRITE
# -------------------------
n_samples = count - 1

cache['num-samples'.encode()] = str(
    n_samples
).encode()

with env.begin(write=True) as txn:

    for k, v in cache.items():

        txn.put(k, v)

print(f"\nCreated Train LMDB with {n_samples} samples")

