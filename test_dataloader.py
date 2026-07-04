from torch.utils.data import DataLoader

from dataset.lmdb_dataset import LMDBDataset

from dataset.transforms import train_transform

from dataset.collate_fn import OCRCollateFn

train_path = "/home/mca/anushri_research_paper/project/recognition/gnhk_lmdb/train"

dataset = LMDBDataset(
train_path,
transform=train_transform
)

loader = DataLoader(
dataset,
batch_size=4,
shuffle=True,
collate_fn=OCRCollateFn()
)

images, labels = next(iter(loader))

print("Image batch shape:", images.shape)

print("Labels:")

for l in labels:
    print(l)
