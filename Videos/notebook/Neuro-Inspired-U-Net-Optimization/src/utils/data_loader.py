import os
import cv2
import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.image import ImageDataGenerator


class MRISegmentationDataGenerator:
    """
    Research-grade MRI Data Generator for segmentation tasks.
    """

    def __init__(
        self,
        dataframe,
        batch_size=8,
        image_size=(256, 256),
        augmentation=None,
        shuffle=True
    ):
        self.df = dataframe.reset_index(drop=True)
        self.batch_size = batch_size
        self.image_size = image_size
        self.augmentation = augmentation
        self.shuffle = shuffle
        self.indices = np.arange(len(self.df))

        if shuffle:
            np.random.shuffle(self.indices)

    def __len__(self):
        return int(np.ceil(len(self.df) / self.batch_size))

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)

    def __iter__(self):
        return self

    def __next__(self):
        batch_indices = self.indices[:self.batch_size]
        self.indices = np.roll(self.indices, -self.batch_size)

        batch_df = self.df.iloc[batch_indices]

        X, y = self._load_batch(batch_df)

        return X, y

    def _load_batch(self, batch_df):
        images = []
        masks = []

        for _, row in batch_df.iterrows():
            img = cv2.imread(row['image_path'])
            mask = cv2.imread(row['mask_path'], 0)

            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            img = cv2.resize(img, self.image_size)
            mask = cv2.resize(mask, self.image_size)

            img = img.astype(np.float32) / 255.0
            mask = (mask > 127).astype(np.float32)

            images.append(img)
            masks.append(mask[..., np.newaxis])

        X = np.array(images, dtype=np.float32)
        y = np.array(masks, dtype=np.float32)

        if self.augmentation:
            X, y = self._augment(X, y)

        return X, y

    def _augment(self, X, y):
        seed = np.random.randint(1e6)

        img_gen = ImageDataGenerator(**self.augmentation)
        mask_gen = ImageDataGenerator(**self.augmentation)

        img_iter = img_gen.flow(X, batch_size=self.batch_size, seed=seed, shuffle=False)
        mask_iter = mask_gen.flow(y, batch_size=self.batch_size, seed=seed, shuffle=False)

        X_aug = next(img_iter)
        y_aug = next(mask_iter)

        return X_aug, y_aug
