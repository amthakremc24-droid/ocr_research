import lmdb
import io

from PIL import Image

from torch.utils.data import Dataset


class LMDBDataset(Dataset):

    def __init__(
        self,
        root,
        processor,
        max_target_length=64
    ):

        self.root = root

        self.processor = processor

        self.max_target_length = (
            max_target_length
        )

        self.env = lmdb.open(
            root,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False
        )

        if not self.env:

            raise RuntimeError(
                f"Cannot open LMDB dataset at {root}"
            )

        with self.env.begin(write=False) as txn:

            self.n_samples = int(
                txn.get(
                    'num-samples'.encode()
                )
            )

    def __len__(self):

        return self.n_samples

    def __getitem__(self, index):

        index += 1

        with self.env.begin(write=False) as txn:

            # =========================================
            # IMAGE
            # =========================================
            img_key = (
                f'image-{index:09d}'
                .encode()
            )

            imgbuf = txn.get(img_key)

            buf = io.BytesIO()

            buf.write(imgbuf)

            buf.seek(0)

            image = Image.open(
                buf
            ).convert("RGB")

            # =========================================
            # LABEL
            # =========================================
            label_key = (
                f'label-{index:09d}'
                .encode()
            )

            text = txn.get(
                label_key
            ).decode("utf-8")

        # =============================================
        # PROCESS IMAGE
        # =============================================
        pixel_values = (
            self.processor(
                images=image,
                return_tensors="pt"
            ).pixel_values.squeeze(0)
        )

        # =============================================
        # PROCESS LABEL
        # =============================================
        labels = self.processor.tokenizer(
            text,
            padding="max_length",
            max_length=self.max_target_length,
            truncation=True
        ).input_ids

        labels = [
            label
            if label != self.processor.tokenizer.pad_token_id
            else -100
            for label in labels
        ]

        return {
            "pixel_values": pixel_values,
            "labels": labels,
            "text": text
        }