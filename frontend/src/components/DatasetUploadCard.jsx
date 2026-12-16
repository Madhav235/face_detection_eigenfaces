import { useRef, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  FolderOpen,
  FolderUp,
  Loader2,
  Upload,
} from 'lucide-react';
import { uploadDataset } from '../services/recognitionApi';

const ALLOWED_EXTENSIONS = /\.(jpe?g|png|pgm)$/i;
const IGNORED_SYSTEM_FILES = new Set(['.ds_store', 'thumbs.db', 'desktop.ini']);

function isIgnoredSystemFile(file) {
  const name = (file.name || '').toLowerCase();
  return IGNORED_SYSTEM_FILES.has(name) || name.startsWith('.');
}

function summarizeSelectedFolder(fileList) {
  const allFiles = Array.from(fileList || []).filter(
    (file) => !isIgnoredSystemFile(file)
  );

  const validFiles = [];
  const invalidFiles = [];

  for (const file of allFiles) {
    if (ALLOWED_EXTENSIONS.test(file.name)) {
      validFiles.push(file);
    } else {
      invalidFiles.push(file.webkitRelativePath || file.name);
    }
  }

  const firstPath =
    validFiles[0]?.webkitRelativePath ||
    allFiles[0]?.webkitRelativePath ||
    '';
  const folderName = firstPath ? firstPath.split('/')[0] : 'Selected Folder';

  const personFolders = new Set();
  let hasFlatFiles = false;
  for (const file of validFiles) {
    const parts = (file.webkitRelativePath || file.name)
      .split('/')
      .filter(Boolean);
    if (parts.length < 3) {
      hasFlatFiles = true;
    } else {
      personFolders.add(parts[parts.length - 2]);
    }
  }

  return {
    folderName,
    validFiles,
    invalidFiles,
    personCount: personFolders.size,
    hasFlatFiles,
  };
}

export default function DatasetUploadCard({
  modelStatus,
  onDatasetProcessed,
}) {
  const folderInputRef = useRef(null);

  const [selectedFolder, setSelectedFolder] = useState(null);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [statusMessage, setStatusMessage] = useState(null);
  const [errorMessage, setErrorMessage] = useState(null);

  const handleFolderChange = (event) => {
    const fileList = event.target.files;
    if (!fileList || fileList.length === 0) return;

    const summary = summarizeSelectedFolder(fileList);
    event.target.value = '';

    setStatusMessage(null);
    setErrorMessage(null);
    setUploadProgress(0);

    if (summary.validFiles.length === 0) {
      setSelectedFolder(null);
      setErrorMessage(
        `No supported images (PGM, JPG, JPEG, PNG) were found in "${summary.folderName}".`
      );
      return;
    }

    if (summary.invalidFiles.length > 0) {
      setSelectedFolder(null);
      const sample = summary.invalidFiles.slice(0, 3).join(', ');
      setErrorMessage(
        `Unsupported file(s) found in "${summary.folderName}": ${sample}. Only PGM, JPG, JPEG, and PNG files are allowed.`
      );
      return;
    }

    if (summary.hasFlatFiles) {
      setSelectedFolder(null);
      setErrorMessage(
        `Invalid folder structure in "${summary.folderName}". Each person must have a separate subfolder (e.g., ${summary.folderName}/person_1/image.jpg).`
      );
      return;
    }

    setSelectedFolder({
      folderName: summary.folderName,
      files: summary.validFiles,
      personCount: summary.personCount,
    });
  };

  const handleUploadAndProcess = async () => {
    if (!selectedFolder || isUploading) return;

    setIsUploading(true);
    setUploadProgress(0);
    setErrorMessage(null);
    setStatusMessage(null);

    try {
      const result = await uploadDataset(selectedFolder.files, (percent) => {
        setUploadProgress(percent);
      });
      setStatusMessage(
        `Processed "${result.datasetName}" (${result.totalImages} images across ${result.numClasses} people, ${result.eigenfacesComponents} Eigenface components).`
      );
      onDatasetProcessed(result);
    } catch (err) {
      setErrorMessage(
        err instanceof Error
          ? err.message
          : 'Failed to upload and process dataset.'
      );
    } finally {
      setIsUploading(false);
    }
  };

  const openFolderPicker = () => {
    if (!isUploading) {
      folderInputRef.current?.click();
    }
  };

  return (
    <section className="mb-6 rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
        <div className="flex items-center gap-2.5">
          <FolderUp className="h-5 w-5 text-blue-600" />
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Dataset Upload
            </h2>
            <p className="text-xs text-slate-500">
              Select a dataset folder with one subfolder per person (PGM, JPG,
              JPEG, PNG).
            </p>
          </div>
        </div>

        {modelStatus?.modelInitialized ? (
          <span className="inline-flex items-center rounded-full bg-blue-50 px-2.5 py-1 text-xs font-medium text-blue-700">
            Model Ready: {modelStatus.datasetName || 'Dataset'} (
            {modelStatus.trainImages} train / {modelStatus.numClasses} classes)
          </span>
        ) : (
          <span className="inline-flex items-center rounded-full bg-amber-50 px-2.5 py-1 text-xs font-medium text-amber-700">
            No Dataset Loaded
          </span>
        )}
      </div>

      <input
        ref={folderInputRef}
        type="file"
        webkitdirectory=""
        directory=""
        multiple
        onChange={handleFolderChange}
        disabled={isUploading}
        className="sr-only"
        aria-label="Select dataset folder"
      />

      <div className="mt-4 flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex min-w-0 flex-1 items-center gap-3 rounded-lg border border-slate-200 bg-slate-50/70 px-4 py-3">
          <FolderOpen className="h-5 w-5 shrink-0 text-slate-500" />
          {selectedFolder ? (
            <div className="min-w-0">
              <p className="truncate text-sm font-medium text-slate-900">
                {selectedFolder.folderName}
              </p>
              <p className="text-xs text-slate-600">
                {selectedFolder.files.length} image
                {selectedFolder.files.length === 1 ? '' : 's'} across{' '}
                {selectedFolder.personCount} person folder
                {selectedFolder.personCount === 1 ? '' : 's'}
              </p>
            </div>
          ) : (
            <p className="text-sm text-slate-500">
              No dataset folder selected yet
            </p>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={openFolderPicker}
            disabled={isUploading}
            className="inline-flex items-center justify-center gap-2 rounded-lg border border-slate-200 bg-white px-4 py-2.5 text-sm font-medium text-slate-700 transition-colors hover:bg-slate-50 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:ring-offset-2 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <FolderOpen className="h-4 w-4" />
            {selectedFolder ? 'Change Folder' : 'Select Folder'}
          </button>

          <button
            type="button"
            onClick={handleUploadAndProcess}
            disabled={!selectedFolder || isUploading}
            className="inline-flex items-center justify-center gap-2 rounded-lg bg-blue-600 px-4 py-2.5 text-sm font-medium text-white transition-colors hover:bg-blue-700 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:ring-offset-2 disabled:cursor-not-allowed disabled:bg-slate-200 disabled:text-slate-500"
          >
            {isUploading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                {uploadProgress < 100
                  ? `Uploading (${uploadProgress}%)...`
                  : 'Processing Eigenfaces...'}
              </>
            ) : (
              <>
                <Upload className="h-4 w-4" />
                Upload and Process
              </>
            )}
          </button>
        </div>
      </div>

      {isUploading && (
        <p className="mt-3 text-xs font-medium text-blue-700">
          {uploadProgress < 100
            ? `Uploading dataset files (${uploadProgress}%)...`
            : 'Dataset uploaded. Running load_dataset() and computing PCA Eigenfaces...'}
        </p>
      )}

      {statusMessage && !isUploading && (
        <div
          role="status"
          className="mt-3 flex items-start gap-2 rounded-lg border border-emerald-200 bg-emerald-50/70 px-3 py-2.5 text-xs font-medium text-emerald-800"
        >
          <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
          <span>{statusMessage}</span>
        </div>
      )}

      {errorMessage && !isUploading && (
        <div
          role="alert"
          className="mt-3 flex items-start gap-2 rounded-lg border border-red-200 bg-red-50/70 px-3 py-2.5 text-xs font-medium text-red-700"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
          <span>{errorMessage}</span>
        </div>
      )}
    </section>
  );
}
