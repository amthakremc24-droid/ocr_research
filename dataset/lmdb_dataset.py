import lmdb
import torch
from torch.utils.data import Dataset
from PIL import Image
import io

class LMDBDataset(Dataset):
    def __init__(self, root, transform=None):
        self.root = root
        self.transform = transform

        self.env = lmdb.open(
            root,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False
        )

        if not self.env:
            raise RuntimeError(f"Cannot open LMDB dataset at {root}")

        with self.env.begin(write=False) as txn:
            self.n_samples = int(txn.get('num-samples'.encode()))

    def __len__(self):
        return self.n_samples

    def __getitem__(self, index):
        index += 1

        with self.env.begin(write=False) as txn:

            # image
            img_key = f'image-{index:09d}'.encode()
            imgbuf = txn.get(img_key)

            buf = io.BytesIO()
            buf.write(imgbuf)
            buf.seek(0)

            image = Image.open(buf).convert('L')

            # label
            label_key = f'label-{index:09d}'.encode()
            label = txn.get(label_key).decode('utf-8')

        if self.transform:
            image = self.transform(image)

        return image, label