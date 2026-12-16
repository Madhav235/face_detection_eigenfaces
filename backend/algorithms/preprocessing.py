"""Image preprocessing utilities for Eigenfaces recognition."""
# Loading The image

import cv2
import os
import numpy as np

def load_image(image_path):
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError('Could not load image')

    return image

def flatten_image(image):
    return image.flatten()

def load_dataset(dataset_path):
        images = []
        labels = []
        for person in sorted(os.listdir(dataset_path)):
            person_path = os.path.join(dataset_path, person)

            if not os.path.isdir(person_path):
                continue

            for filename in sorted(os.listdir(person_path)):
                image_path = os.path.join(person_path, filename)

                image = load_image(image_path)
                vector = flatten_image(image)

                images.append(vector)
                labels.append(person)

        X = np.array(images)
        y = np.array(labels)

        return X, y