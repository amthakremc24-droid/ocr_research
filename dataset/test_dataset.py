from lmdb_dataset import LMDBDataset
from transforms import train_transform

train_path = "/home/mca/anushri_research_paper/project/recognition/gnhk_lmdb/train"

dataset = LMDBDataset(
    train_path,
    transform=train_transform
)

print("Dataset size:", len(dataset))

image, label = dataset[0]

print("Label:", label)
print("Tensor shape:", image.shape)
print("Min pixel:", image.min().item())
print("Max pixel:", image.max().item())