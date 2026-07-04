
import torch

path = "best_model.pth"

try:

    checkpoint = torch.load(
        path,
        map_location="cpu"
    )

    print("Checkpoint loaded successfully!")

except Exception as e:

    print("Error:")
    print(e)

