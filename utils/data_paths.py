import os


def imagenet_image_root(data_root):
    candidates = (
        os.path.join(data_root, "ImageNet1k"),
        os.path.join(data_root, "imagenet", "images"),
        os.path.join(data_root, "imagenet"),
    )

    for candidate in candidates:
        train_dir = os.path.join(candidate, "train")
        if not os.path.isdir(train_dir):
            continue

        first_class = next(
            (entry.path for entry in os.scandir(train_dir) if entry.is_dir()),
            None,
        )
        if first_class and next(os.scandir(first_class), None):
            return candidate

    return candidates[-1]
