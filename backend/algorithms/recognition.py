"""Face recognition and classification logic."""

import numpy as np

def calculate_euclidean_distance(face1, face2):
    distance = np.sqrt(np.sum((face1 - face2) ** 2))
    return distance


def find_nearest_face(test_face, train_weights):
    distances = []

    for train_face in train_weights:
        distance = calculate_euclidean_distance(
            test_face,
            train_face
        )

        distances.append(distance)

    nearest_index = np.argmin(distances)

    return nearest_index, distances[nearest_index]


def predict_face(test_face, train_weights, y_train):
    nearest_index, minimum_distance = find_nearest_face(
        test_face,
        train_weights
    )

    predicted_label = y_train[nearest_index]

    return predicted_label, minimum_distance