import os

data_root = os.environ.get("MY_DATA")
if not data_root:
    raise RuntimeError("MY_DATA must point to the shared dataset root")

imagenet_dir = os.path.join(data_root, "ImageNet1k")
if not os.path.isfile(os.path.join(imagenet_dir, "classnames.txt")):
    imagenet_dir = os.path.join(data_root, "imagenet")

with open(os.path.join(imagenet_dir, "classnames.txt")) as f:
    all_classes = dict(line.strip().split(' ', 1) for line in f if line.strip())


with open(os.path.join(os.path.dirname(__file__), "class_list.txt")) as f:
    subset_ids = set(line.strip() for line in f if line.strip())



subset_classes = {cls_id: all_classes[cls_id] for cls_id in subset_ids if cls_id in all_classes}

with open("classnames.txt", "w") as f:
    for cls_id in subset_ids:
        if cls_id in subset_classes:
            f.write(f"{cls_id} {subset_classes[cls_id]}\n")
