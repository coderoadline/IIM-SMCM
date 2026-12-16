import os
import shutil
from tqdm import tqdm
import argparse
from pathlib import Path
from utils.data_paths import imagenet_image_root


def data_root():
    value = os.environ.get("MY_DATA")
    if not value:
        raise RuntimeError("MY_DATA must point to the shared dataset root")
    return Path(value)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Create ImageNet subset',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--in_dataset', default='ImageNet10', type=str,
                        choices=['ImageNet10', 'ImageNet20', 'ImageNet100'], help='in-distribution dataset')
    root = data_root()
    imagenet_dir = imagenet_image_root(str(root))
    parser.add_argument('--src-dir', default=str(imagenet_dir), type=str,
                        help='full path of ImageNet-1k')
    parser.add_argument('--dst-dir', default=str(root), type=str,
                        help='root dir of in_dataset')
    args = parser.parse_args()
    dst_path = os.path.join(args.dst_dir, f"{args.in_dataset}")
    os.makedirs(dst_path, exist_ok=True)

    for split in ['train', 'val']:
        with open(os.path.join('data',f'{args.in_dataset}','class_list.txt')) as file:
            for line in tqdm(file.readlines()):
                cls = line.strip()
                shutil.copytree(os.path.join(args.src_dir, split, cls), os.path.join(dst_path, split, cls), dirs_exist_ok=True)
