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


def predict_face(test_face, train_weights, y_train, threshold):
    nearest_index, minimum_distance = find_nearest_face(
        test_face,
        train_weights
    )

    if minimum_distance > threshold:
        return "Unknown", minimum_distance

    predicted_label = y_train[nearest_index]

    return predicted_label, minimum_distance


def calibrate_distance_threshold(
    train_weights,
    y_train,
    test_weights=None,
    y_test=None,
):

    if test_weights is not None and y_test is not None and len(test_weights) > 0:
        all_distances = []
        correct_distances = []

        for test_face, actual_label in zip(test_weights, y_test):
            nearest_index, distance = find_nearest_face(test_face, train_weights)
            dist_val = float(distance)
            all_distances.append(dist_val)
            if y_train[nearest_index] == actual_label:
                correct_distances.append(dist_val)

        reference = np.array(
            correct_distances if correct_distances else all_distances,
            dtype=float,
        )
        threshold = float(np.mean(reference) + 1.5 * np.std(reference))
        if threshold > 0.0:
            return threshold


    same_class_distances = []
    diff_class_distances = []
    num_train = len(train_weights)

    for i in range(num_train):
        same_min = None
        diff_min = None
        for j in range(num_train):
            if i == j:
                continue
            dist_val = float(
                calculate_euclidean_distance(train_weights[i], train_weights[j])
            )
            if y_train[i] == y_train[j]:
                if same_min is None or dist_val < same_min:
                    same_min = dist_val
            else:
                if diff_min is None or dist_val < diff_min:
                    diff_min = dist_val

        if same_min is not None:
            same_class_distances.append(same_min)
        if diff_min is not None:
            diff_class_distances.append(diff_min)

    if same_class_distances:
        ref = np.array(same_class_distances, dtype=float)
        threshold = float(np.mean(ref) + 1.5 * np.std(ref))
        if threshold > 0.0:
            return threshold

    if diff_class_distances:
        return float(0.5 * min(diff_class_distances))

    return 1e-6