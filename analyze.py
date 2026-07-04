import lmdb
import hashlib

train_path = "/home/mca/anushri_research_paper/project/recognition/gnhk_lmdb/train"
valid_path = "/home/mca/anushri_research_paper/project/recognition/gnhk_lmdb/valid"

def get_image_hashes(path, max_samples=5000):
    env = lmdb.open(
        path,
        readonly=True,
        lock=False,
        readahead=False,
        meminit=False
    )

    hashes = []

    with env.begin(write=False) as txn:
        n_samples = int(txn.get('num-samples'.encode()))

        limit = min(n_samples, max_samples)

        for i in range(1, limit + 1):
            image_key = f'image-{i:09d}'.encode()
            image_bin = txn.get(image_key)

            if image_bin is not None:
                md5 = hashlib.md5(image_bin).hexdigest()
                hashes.append(md5)

    return hashes

train_hashes = get_image_hashes(train_path)
valid_hashes = get_image_hashes(valid_path)

common = set(train_hashes).intersection(set(valid_hashes))

print("Train hashes:", len(set(train_hashes)))
print("Valid hashes:", len(set(valid_hashes)))
print("Exact overlapping images:", len(common))