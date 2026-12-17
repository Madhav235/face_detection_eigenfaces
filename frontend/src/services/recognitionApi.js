import axios from 'axios';

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL ||
  'https://face-detection-eigenfaces-wtnk.vercel.app'
).replace(/\/+$/, '');
const RECOGNIZE_ENDPOINT = `${API_BASE_URL}/recognize`;
const UPLOAD_DATASET_ENDPOINT = `${API_BASE_URL}/upload-dataset`;
const MEAN_FACE_VISUALIZATION_ENDPOINT = `${API_BASE_URL}/visualizations/mean-face`;
const EIGENFACES_VISUALIZATION_ENDPOINT = `${API_BASE_URL}/visualizations/eigenfaces`;

/**
 * Extracts a readable error message from an Axios or API error.
 */
function extractErrorMessage(error) {
  if (axios.isAxiosError(error)) {
    if (error.response) {
      const data = error.response.data;
      if (typeof data === 'string' && data.trim()) {
        return data;
      }
      if (data && typeof data === 'object') {
        if (typeof data.detail === 'string') {
          return data.detail;
        }
        if (Array.isArray(data.detail) && data.detail.length > 0) {
          return data.detail
            .map((item) => item?.msg || JSON.stringify(item))
            .join('; ');
        }
        if (typeof data.message === 'string') {
          return data.message;
        }
        if (typeof data.error === 'string') {
          return data.error;
        }
      }
      return `Request failed with status ${error.response.status}.`;
    }

    if (error.request) {
      return `Unable to reach the FastAPI server at ${API_BASE_URL}. Please verify the backend is running and CORS is enabled.`;
    }
  }

  return error instanceof Error
    ? error.message
    : 'An unexpected error occurred during recognition.';
}

/**
 * Normalizes backend JSON fields into { identity, euclideanDistance }.
 */
function normalizeRecognitionResponse(data) {
  if (!data || typeof data !== 'object') {
    throw new Error('Invalid response received from the recognition server.');
  }

  const identity =
    data.identity ??
    data.predicted_identity ??
    data.person ??
    data.predicted_person ??
    data.label ??
    data.predicted_label ??
    data.name;

  const rawDistance =
    data.euclidean_distance ??
    data.distance ??
    data.minimum_distance ??
    data.min_distance;

  if (
    identity === undefined ||
    identity === null ||
    String(identity).trim() === ''
  ) {
    throw new Error('The server response did not include a predicted identity.');
  }

  const euclideanDistance = Number(rawDistance);
  if (
    rawDistance === undefined ||
    rawDistance === null ||
    !Number.isFinite(euclideanDistance)
  ) {
    throw new Error(
      'The server response did not include a valid Euclidean distance.'
    );
  }

  const rawThreshold = data.threshold ?? data.distance_threshold;
  const threshold =
    rawThreshold !== undefined &&
    rawThreshold !== null &&
    Number.isFinite(Number(rawThreshold))
      ? Number(rawThreshold)
      : null;

  return {
    identity: String(identity),
    euclideanDistance,
    threshold,
  };
}

/**
 * Uploads an image file to POST ${API_BASE_URL}/recognize as multipart/form-data
 * using field name "file".
 *
 * @param {File} file
 * @returns {Promise<{ identity: string, euclideanDistance: number }>}
 */
export async function recognizeFace(file) {
  const formData = new FormData();
  formData.append('file', file);

  try {
    const response = await axios.post(RECOGNIZE_ENDPOINT, formData);
    return normalizeRecognitionResponse(response.data);
  } catch (error) {
    throw new Error(extractErrorMessage(error));
  }
}

/**
 * Fetches current backend API and Eigenfaces model initialization status.
 */
export async function getModelStatus() {
  try {
    const response = await axios.get(`${API_BASE_URL}/`);
    const data = response.data || {};
    return {
      modelInitialized: Boolean(data.model_initialized),
      datasetName: data.dataset_name ?? null,
      totalImages: data.total_images ?? 0,
      numClasses: data.num_classes ?? 0,
      trainImages: data.train_images ?? 0,
      testImages: data.test_images ?? 0,
      eigenfacesComponents: data.eigenfaces_components ?? 0,
      message: data.message ?? '',
    };
  } catch (error) {
    throw new Error(extractErrorMessage(error));
  }
}

/**
 * Uploads a dataset folder (files + relative paths) to POST /upload-dataset
 * and triggers Eigenfaces PCA training on the backend.
 *
 * @param {File[]} files
 * @param {(percent: number) => void} [onUploadProgress]
 */
export async function uploadDataset(files, onUploadProgress) {
  const formData = new FormData();
  for (const file of files) {
    formData.append('files', file);
    formData.append('relative_paths', file.webkitRelativePath || file.name);
  }

  try {
    const response = await axios.post(UPLOAD_DATASET_ENDPOINT, formData, {
      onUploadProgress: (progressEvent) => {
        if (!onUploadProgress || !progressEvent.total) return;
        const percent = Math.round(
          (progressEvent.loaded * 100) / progressEvent.total
        );
        onUploadProgress(percent);
      },
    });
    const data = response.data || {};
    return {
      message: data.message ?? 'Dataset uploaded and processed successfully.',
      datasetName: data.dataset_name ?? null,
      totalImages: data.total_images ?? 0,
      numClasses: data.num_classes ?? 0,
      trainImages: data.train_images ?? 0,
      testImages: data.test_images ?? 0,
      eigenfacesComponents: data.eigenfaces_components ?? 0,
      splitApplied: Boolean(data.split_applied),
    };
  } catch (error) {
    throw new Error(extractErrorMessage(error));
  }
}

/**
 * Fetches the active model's mean face PNG and metadata.
 */
export async function getMeanFaceVisualization() {
  try {
    const response = await axios.get(MEAN_FACE_VISUALIZATION_ENDPOINT);
    const data = response.data || {};
    if (!data.image) {
      throw new Error('Mean face image data is missing from the server response.');
    }
    return {
      image: data.image,
      width: data.width,
      height: data.height,
      trainImages: data.train_images,
      datasetName: data.dataset_name ?? null,
    };
  } catch (error) {
    throw new Error(extractErrorMessage(error));
  }
}

/**
 * Fetches a paginated slice of the active model's selected eigenfaces.
 *
 * @param {number} [page=1]
 * @param {number} [limit=24]
 */
export async function getEigenfacesVisualizations(page = 1, limit = 24) {
  try {
    const response = await axios.get(EIGENFACES_VISUALIZATION_ENDPOINT, {
      params: { page, limit },
    });
    const data = response.data || {};
    return {
      datasetName: data.dataset_name ?? null,
      width: data.width,
      height: data.height,
      totalEigenfaces: data.total_eigenfaces ?? 0,
      page: data.page ?? page,
      limit: data.limit ?? limit,
      totalPages: data.total_pages ?? 1,
      eigenfaces: Array.isArray(data.eigenfaces) ? data.eigenfaces : [],
    };
  } catch (error) {
    throw new Error(extractErrorMessage(error));
  }
}
