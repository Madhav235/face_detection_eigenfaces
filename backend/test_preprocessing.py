from algorithms.preprocessing import load_dataset
from algorithms.eigenfaces import calculate_mean_face, center_data, calculate_covariance, calculate_eigenvalue_eigenvector,sort_eigenvalues, generate_eigenfaces, normalize_eigenfaces,calculate_explained_variance,calculate_cumulative_variance, select_components, select_eigenfaces, project_faces 
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import numpy as np
from algorithms.recognition import calibrate_distance_threshold, predict_face

# test the mean face processing
X, y = load_dataset("dataset/att_faces")

mean_face = calculate_mean_face(X)

print("Mean face shape:", mean_face.shape)
print("First 10 mean pixel values:", mean_face[:10])


# # Visualize the mean face
# mean_image = mean_face.reshape(112, 92)

# plt.imshow(mean_image, cmap="gray")
# plt.title("Mean Face")
# plt.axis("off")
# plt.show()

# center face test
centered_data = center_data(X, mean_face)

print("Centered data shape:", centered_data.shape)
print("Mean of centered data:", np.mean(centered_data, axis=0)[:10])

cov_matrix = calculate_covariance(centered_data)

print("Covariance matrix shape:", cov_matrix.shape)
print("First 10 covariance matrix values:", cov_matrix[:10])

# test eigenvector, eigenvalue

eigenvalues, eigenvectors = calculate_eigenvalue_eigenvector(cov_matrix)

print("Eigenvalues shape:", eigenvalues.shape)
print("Eigenvectors shape:", eigenvectors.shape)
print("First 10 eigenvalues:", eigenvalues[:10])
print("Smallest eigenvalue:", eigenvalues[0])
print("Largest eigenvalue:", eigenvalues[-1])

# check sorting eigenvalues

sorted_eigenvalues, sorted_eigenvectors = sort_eigenvalues(
    eigenvalues, eigenvectors
)

print("First 10 sorted eigenvalues:", sorted_eigenvalues[:10])
print("Sorted eigenvectors shape:", sorted_eigenvectors.shape)

# test regenerated eigenfaces

eigenfaces = generate_eigenfaces(centered_data, sorted_eigenvectors)

print("Eigenfaces shape:", eigenfaces.shape)

#test normalized eigenfaces

normalized_eigenfaces = normalize_eigenfaces(eigenfaces)

print("Normalized eigenfaces shape:", normalized_eigenfaces.shape)
print("First 5 norms:", np.linalg.norm(normalized_eigenfaces[:, :5], axis=0))

# visualizing eigenfaces
# import matplotlib.pyplot as plt

# fig, axes = plt.subplots(1, 5, figsize=(15, 4))

# for i in range(5):
#     eigenface = normalized_eigenfaces[:, i].reshape(112, 92)

#     axes[i].imshow(eigenface, cmap="gray")
#     axes[i].set_title(f"Eigenface {i + 1}")
#     axes[i].axis("off")

# plt.show()


# variance percentage
explained_variance = calculate_explained_variance(sorted_eigenvalues)

print("First 10 explained variance:", explained_variance[:10])
print("Total explained variance:", np.sum(explained_variance))

# Calculate cumulative variance
cumulative_variance = calculate_cumulative_variance(explained_variance)

print("First 10 cumulative variance:", cumulative_variance[:10])
print("Variance captured by first 50:", cumulative_variance[49])

# top k selections value

k = select_components(cumulative_variance)

print("Selected number of eigenfaces:", k)
print("Variance captured:", cumulative_variance[k - 1])

# testing selected eigrnfaces

selected_eigenfaces = select_eigenfaces(normalized_eigenfaces, k)

print("Selected eigenfaces shape:", selected_eigenfaces.shape)

# retrieving weights

weights = project_faces(centered_data, selected_eigenfaces)

print("Projected data shape:", weights.shape)
print("First face weights:", weights[0][:10])

# test train test split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)
print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
print("Training labels:", y_train.shape)
print("Testing labels:", y_test.shape)

# testing using trainning data only

mean_face = calculate_mean_face(X_train)
print("Mean face shape:", mean_face.shape)

centered_train = center_data(X_train, mean_face)
centered_test = center_data(X_test, mean_face)

print("Centered training shape:", centered_train.shape)
print("Centered testing shape:", centered_test.shape)

covariance_matrix = calculate_covariance(centered_train)
print("Covariance matrix shape:", covariance_matrix.shape)

eigenvalues, eigenvectors = calculate_eigenvalue_eigenvector(
    covariance_matrix
)
print("Eigenvalues shape:", eigenvalues.shape)
print("Eigenvectors shape:", eigenvectors.shape)

sorted_eigenvalues, sorted_eigenvectors = sort_eigenvalues(
    eigenvalues, eigenvectors
)

print("First 10 sorted eigenvalues:", sorted_eigenvalues[:10])
print("Sorted eigenvectors shape:", sorted_eigenvectors.shape)

eigenfaces = generate_eigenfaces(
    centered_train,
    sorted_eigenvectors
)

print("Eigenfaces shape:", eigenfaces.shape)

normalized_eigenfaces = normalize_eigenfaces(eigenfaces)

print("Normalized Eigenfaces shape:", normalized_eigenfaces.shape)

norms = np.linalg.norm(normalized_eigenfaces, axis=0)
print("First 5 norms:", norms[:5])

explained_variance = calculate_explained_variance(
    sorted_eigenvalues
)

print("First 10 explained variances:", explained_variance[:10])
print("Total explained variance:", np.sum(explained_variance))

cumulative_variance = calculate_cumulative_variance(
    explained_variance
)

print("First 10 cumulative variances:", cumulative_variance[:10])


k = select_components(cumulative_variance)

print("Selected components:", k)
print("Variance captured:", cumulative_variance[k - 1])


selected_eigenfaces = select_eigenfaces(normalized_eigenfaces, k)

print("Selected Eigenfaces shape:", selected_eigenfaces.shape)


train_weights = project_faces(centered_train, selected_eigenfaces)

print("Training weights shape:", train_weights.shape)


test_weights = project_faces(centered_test, selected_eigenfaces)

print("Testing weights shape:", test_weights.shape)


print("First training face weights:", train_weights[0][:10])

print("First testing face weights:", test_weights[0][:10])

# Calibrate distance threshold using validation data

threshold = calibrate_distance_threshold(
    train_weights,
    y_train,
    test_weights=test_weights,
    y_test=y_test,
)
print("Calibrated Euclidean distance threshold:", threshold)

# Test face prediction

predicted_label, distance = predict_face(
    test_weights[0],
    train_weights,
    y_train,
    threshold,
)

print("Actual identity:", y_test[0])
print("Predicted identity:", predicted_label)
print("Euclidean distance:", distance)

# for all 120 images

predictions = []

for test_face in test_weights:
    predicted_label, distance = predict_face(
        test_face,
        train_weights,
        y_train,
        threshold,
    )

    predictions.append(predicted_label)

print("Total predictions:", len(predictions))
print("First 10 predictions:", predictions[:10])
print("First 10 actual labels:", y_test[:10])

# accuracy percentage

correct_predictions = np.sum(predictions == y_test)

accuracy = (correct_predictions / len(y_test)) * 100

print("Correct predictions:", correct_predictions)
print("Incorrect predictions:", len(y_test) - correct_predictions)
print("Recognition accuracy:", accuracy, "%")