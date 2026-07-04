import random
import torchvision.transforms as transforms
from PIL import ImageFilter

# =====================================================
# IMAGE SIZE
# =====================================================
IMG_HEIGHT = 64
IMG_WIDTH = 384

# =====================================================
# TIER 2 TOGGLE
# Set to False to instantly fall back to the pre-Tier-2
# pipeline without touching anything else, e.g. for an
# ablation comparison run.
# =====================================================
ENABLE_ELASTIC_TRANSFORM = True

# =====================================================
# RANDOM BLUR
# =====================================================
class RandomBlur:
    def __call__(self, img):
        if random.random() < 0.3:
            return img.filter(
                ImageFilter.GaussianBlur(radius=1)
            )
        return img


# =====================================================
# BUILD TRAIN TRANSFORM PIPELINE
# =====================================================
_train_transform_steps = [
    # -------------------------
    # RESIZE
    # -------------------------
    transforms.Resize(
        (IMG_HEIGHT, IMG_WIDTH)
    ),
    # -------------------------
    # SMALL ROTATION
    # -------------------------
    transforms.RandomRotation(
        degrees=3,
        fill=255
    ),
    # -------------------------
    # AFFINE TRANSFORM
    # -------------------------
    transforms.RandomAffine(
        degrees=0,
        translate=(0.03, 0.03),
        scale=(0.95, 1.05),
        shear=2,
        fill=255
    ),
]

if ENABLE_ELASTIC_TRANSFORM:

    # -------------------------
    # ELASTIC TRANSFORM (Tier 2)
    # Targets confusable_swap error bucket (visual
    # similarity errors like o/0, n/m, l/1) by simulating
    # natural handwriting stroke distortion. p=0.2 keeps
    # it a minority augmentation, not a majority one.
    # -------------------------
    _train_transform_steps.append(
        transforms.RandomApply(
            [
                transforms.ElasticTransform(
                    alpha=15.0,
                    sigma=3.0
                )
            ],
            p=0.2
        )
    )

_train_transform_steps.extend([
    # -------------------------
    # BRIGHTNESS / CONTRAST
    # -------------------------
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2
    ),
    # -------------------------
    # RANDOM BLUR
    # -------------------------
    RandomBlur(),
    # -------------------------
    # TO TENSOR
    # -------------------------
    transforms.ToTensor(),
    # -------------------------
    # NORMALIZATION
    # -------------------------
    transforms.Normalize(
        mean=[0.5],
        std=[0.5]
    )
])

# =====================================================
# TRAIN TRANSFORM
# =====================================================
train_transform = transforms.Compose(_train_transform_steps)

# =====================================================
# VALID TRANSFORM (unchanged — no augmentation at eval)
# =====================================================
valid_transform = transforms.Compose([
    transforms.Resize(
        (IMG_HEIGHT, IMG_WIDTH)
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5],
        std=[0.5]
    )
])
# import random

# import torchvision.transforms as transforms

# from PIL import ImageFilter


# # =====================================================
# # IMAGE SIZE
# # =====================================================
# IMG_HEIGHT = 64
# IMG_WIDTH = 384


# # =====================================================
# # RANDOM BLUR
# # =====================================================
# class RandomBlur:

#     def __call__(self, img):

#         if random.random() < 0.3:

#             return img.filter(
#                 ImageFilter.GaussianBlur(radius=1)
#             )

#         return img


# # =====================================================
# # TRAIN TRANSFORM
# # =====================================================
# train_transform = transforms.Compose([

#     # -------------------------
#     # RESIZE
#     # -------------------------
#     transforms.Resize(
#         (IMG_HEIGHT, IMG_WIDTH)
#     ),

#     # -------------------------
#     # SMALL ROTATION
#     # -------------------------
#     transforms.RandomRotation(
#         degrees=3,
#         fill=255
#     ),

#     # -------------------------
#     # AFFINE TRANSFORM
#     # -------------------------
#     transforms.RandomAffine(
#         degrees=0,
#         translate=(0.03, 0.03),
#         scale=(0.95, 1.05),
#         shear=2,
#         fill=255
#     ),

#     # -------------------------
#     # BRIGHTNESS / CONTRAST
#     # -------------------------
#     transforms.ColorJitter(
#         brightness=0.2,
#         contrast=0.2
#     ),

#     # -------------------------
#     # RANDOM BLUR
#     # -------------------------
#     RandomBlur(),

#     # -------------------------
#     # TO TENSOR
#     # -------------------------
#     transforms.ToTensor(),

#     # -------------------------
#     # NORMALIZATION
#     # -------------------------
#     transforms.Normalize(
#         mean=[0.5],
#         std=[0.5]
#     )
# ])


# # =====================================================
# # VALID TRANSFORM
# # =====================================================
# valid_transform = transforms.Compose([

#     transforms.Resize(
#         (IMG_HEIGHT, IMG_WIDTH)
#     ),

#     transforms.ToTensor(),

#     transforms.Normalize(
#         mean=[0.5],
#         std=[0.5]
#     )
# ])

