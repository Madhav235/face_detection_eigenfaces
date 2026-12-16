"""Eigenfaces computation (PCA) utilities."""
import numpy as np

def calculate_mean_face(X):
    mean_face = np.mean(X, axis = 0)

    return mean_face

def center_data(X, mean_face):
    centered_data = X - mean_face
    return centered_data

def calculate_covariance(centered_data):
    covariance_matrix = centered_data @ centered_data.T
    return covariance_matrix
    

def calculate_eigenvalue_eigenvector(covariance_matrix):
    eigenvalue, eigenvector = np.linalg.eigh(covariance_matrix)
    return eigenvalue, eigenvector

def sort_eigenvalues(eigenvalues, eigenvectors):
    indices = np.argsort(eigenvalues)[::-1]

    sorted_eigenvalues = eigenvalues[indices]
    sorted_eigenvectors = eigenvectors[:, indices]

    return sorted_eigenvalues, sorted_eigenvectors

def generate_eigenfaces(centered_data, eigenvectors):
    eigenfaces = centered_data.T @ eigenvectors

    return eigenfaces

def normalize_eigenfaces(eigenfaces):
    norms = np.linalg.norm(eigenfaces, axis=0)
    normalized_eigenfaces = eigenfaces / norms
    return normalized_eigenfaces

def calculate_explained_variance(eigenvalues):
    total_variance = np.sum(eigenvalues)
    explained_variance = eigenvalues / total_variance
    return explained_variance

def calculate_cumulative_variance(explained_variance):
    cumulative_variance = np.cumsum(explained_variance)

    return cumulative_variance

def select_components(cumulative_variance, threshold=0.95):
    k = np.argmax(cumulative_variance >= threshold) + 1

    return k

def select_eigenfaces(normalized_eigenfaces, k):
    selected_eigenfaces = normalized_eigenfaces[:, :k]

    return selected_eigenfaces

def project_faces(centered_data, selected_eigenfaces):
    weights = centered_data @ selected_eigenfaces

    return weights