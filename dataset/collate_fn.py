import torch

class OCRCollateFn:


    def __call__(self, batch):

        images = []
        labels = []

        for image, label in batch:

            images.append(image)

            labels.append(label)

        images = torch.stack(images)

        return images, labels

