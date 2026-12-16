import { useRef, useState } from 'react';
import { Image as ImageIcon, Upload } from 'lucide-react';

const ALLOWED_MIME_TYPES = new Set([
  'image/jpeg',
  'image/png',
  'image/x-portable-graymap',
  'image/x-pgm',
  'image/pgm',
]);
const ALLOWED_EXTENSIONS = /\.(jpe?g|png|pgm)$/i;

function isValidImageFile(file) {
  if (!file) return false;
  if (file.type && ALLOWED_MIME_TYPES.has(file.type.toLowerCase())) {
    return true;
  }
  return ALLOWED_EXTENSIONS.test(file.name);
}

function formatFileSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export default function ImageUploadCard({
  file,
  previewUrl,
  disabled,
  onFileSelect,
  onValidationError,
}) {
  const [isDragging, setIsDragging] = useState(false);
  const inputRef = useRef(null);

  const handleSelectedFile = (candidate) => {
    if (!candidate) return;
    if (!isValidImageFile(candidate)) {
      onValidationError('Please upload a valid JPG, JPEG, PNG, or PGM image.');
      return;
    }
    onFileSelect(candidate);
  };

  const handleInputChange = (event) => {
    const selected = event.target.files?.[0];
    handleSelectedFile(selected);
    event.target.value = '';
  };

  const handleDragOver = (event) => {
    event.preventDefault();
    if (!disabled) {
      setIsDragging(true);
    }
  };

  const handleDragLeave = (event) => {
    event.preventDefault();
    setIsDragging(false);
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setIsDragging(false);
    if (disabled) return;

    const droppedFile = event.dataTransfer.files?.[0];
    handleSelectedFile(droppedFile);
  };

  const openFilePicker = () => {
    if (!disabled) {
      inputRef.current?.click();
    }
  };

  const handleKeyDown = (event) => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      openFilePicker();
    }
  };

  return (
    <div>
      <input
        ref={inputRef}
        type="file"
        accept=".jpg,.jpeg,.png,.pgm,image/jpeg,image/png,image/x-portable-graymap"
        onChange={handleInputChange}
        disabled={disabled}
        className="sr-only"
        aria-label="Upload face image"
      />

      {!previewUrl ? (
        <div
          role="button"
          tabIndex={disabled ? -1 : 0}
          onClick={openFilePicker}
          onKeyDown={handleKeyDown}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          aria-disabled={disabled}
          className={`flex min-h-72 flex-col items-center justify-center rounded-lg border-2 border-dashed px-6 py-10 text-center transition-colors focus:outline-none focus:ring-2 focus:ring-blue-500 focus:ring-offset-2 ${
            disabled
              ? 'cursor-not-allowed border-slate-200 bg-slate-50 opacity-60'
              : isDragging
                ? 'cursor-pointer border-blue-500 bg-blue-50/70'
                : 'cursor-pointer border-slate-300 bg-slate-50/50 hover:border-blue-400 hover:bg-blue-50/40'
          }`}
        >
          <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-full bg-blue-50 text-blue-600">
            <Upload className="h-6 w-6" />
          </div>
          <p className="text-sm font-medium text-slate-800">
            Drag and drop a face image here, or{' '}
            <span className="text-blue-600 underline decoration-blue-300 underline-offset-2">
              browse
            </span>
          </p>
          <p className="mt-1.5 text-xs text-slate-500">
            Supported formats: JPG, JPEG, PNG, PGM
          </p>
        </div>
      ) : (
        <div
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          className={`rounded-lg border p-3 transition-colors ${
            isDragging
              ? 'border-blue-500 bg-blue-50/40'
              : 'border-slate-200 bg-slate-50'
          }`}
        >
          <div className="flex h-72 items-center justify-center overflow-hidden rounded-md bg-white border border-slate-200">
            <img
              src={previewUrl}
              alt={file?.name ? `Preview of ${file.name}` : 'Uploaded face preview'}
              className="h-full w-full object-contain"
            />
          </div>

          <div className="mt-3 flex items-center justify-between gap-3 px-1">
            <div className="flex min-w-0 items-center gap-2 text-xs text-slate-600">
              <ImageIcon className="h-4 w-4 shrink-0 text-slate-400" />
              <span className="truncate font-medium text-slate-700">
                {file?.name}
              </span>
              {file?.size !== undefined && (
                <span className="shrink-0 text-slate-400">
                  ({formatFileSize(file.size)})
                </span>
              )}
            </div>

            <button
              type="button"
              onClick={openFilePicker}
              disabled={disabled}
              className="shrink-0 text-xs font-medium text-blue-600 hover:text-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
            >
              Change image
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
