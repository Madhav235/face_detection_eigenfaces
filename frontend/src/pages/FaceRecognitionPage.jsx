import { useEffect, useState } from 'react';
import { Loader2, RotateCcw, ScanFace } from 'lucide-react';
import DatasetUploadCard from '../components/DatasetUploadCard';
import FaceVisualizationsModal from '../components/FaceVisualizationsModal';
import FaceVisualizationsSection from '../components/FaceVisualizationsSection';
import ImageUploadCard from '../components/ImageUploadCard';
import RecognitionResultCard from '../components/RecognitionResultCard';
import { getModelStatus, recognizeFace } from '../services/recognitionApi';
import { createImagePreview } from '../utils/imagePreview';

export default function FaceRecognitionPage() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [result, setResult] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);
  const [validationError, setValidationError] = useState(null);
  const [modelStatus, setModelStatus] = useState(null);
  const [datasetVersion, setDatasetVersion] = useState(0);
  const [isVisualizationModalOpen, setIsVisualizationModalOpen] =
    useState(false);
  const [visualizationTab, setVisualizationTab] = useState('mean');

  useEffect(() => {
    let isMounted = true;
    getModelStatus()
      .then((status) => {
        if (isMounted) {
          setModelStatus(status);
          if (status.modelInitialized) {
            setDatasetVersion((prev) => prev + 1);
          }
        }
      })
      .catch(() => {
        if (isMounted) {
          setModelStatus(null);
        }
      });

    return () => {
      isMounted = false;
    };
  }, []);

  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl(null);
      return;
    }

    let isCancelled = false;
    let revokePreview = () => {};

    createImagePreview(selectedFile)
      .then(({ url, revoke }) => {
        if (isCancelled) {
          revoke();
          return;
        }
        revokePreview = revoke;
        setPreviewUrl(url);
      })
      .catch((err) => {
        if (isCancelled) return;
        setPreviewUrl(null);
        setSelectedFile(null);
        setValidationError(
          err instanceof Error ? err.message : 'Unable to preview the selected image.'
        );
      });

    return () => {
      isCancelled = true;
      revokePreview();
    };
  }, [selectedFile]);

  const handleFileSelect = (file) => {
    setSelectedFile(file);
    setResult(null);
    setError(null);
    setValidationError(null);
  };

  const handleValidationError = (message) => {
    setValidationError(message);
  };

  const handleRecognize = async () => {
    if (!selectedFile || isLoading) return;

    setIsLoading(true);
    setError(null);
    setValidationError(null);

    try {
      const recognitionResult = await recognizeFace(selectedFile);
      setResult(recognitionResult);
    } catch (err) {
      setResult(null);
      setError(
        err instanceof Error ? err.message : 'Face recognition request failed.'
      );
    } finally {
      setIsLoading(false);
    }
  };

  const handleClear = () => {
    if (isLoading) return;
    setSelectedFile(null);
    setResult(null);
    setError(null);
    setValidationError(null);
  };

  const handleDatasetProcessed = (summary) => {
    setModelStatus({
      modelInitialized: true,
      datasetName: summary.datasetName,
      totalImages: summary.totalImages,
      numClasses: summary.numClasses,
      trainImages: summary.trainImages,
      testImages: summary.testImages,
      eigenfacesComponents: summary.eigenfacesComponents,
      message: summary.message,
    });
    setDatasetVersion((prev) => prev + 1);
    setResult(null);
    setError(null);
  };

  const handleOpenVisualizations = (tab) => {
    setVisualizationTab(tab);
    setIsVisualizationModalOpen(true);
  };

  const canClear = Boolean(
    selectedFile || result || error || validationError
  );

  return (
    <main className="min-h-screen bg-slate-50 px-4 py-10 sm:px-6 lg:px-8">
      <div className="mx-auto max-w-5xl">
        <header className="mb-8">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-blue-600 text-white">
              <ScanFace className="h-5 w-5" />
            </div>
            <h1 className="text-2xl font-semibold tracking-tight text-slate-900 sm:text-3xl">
              Eigenfaces Face Recognition
            </h1>
          </div>
          <p className="mt-2 text-sm text-slate-600">
            Upload a dataset folder to train Eigenfaces, then upload a face image
            to identify the closest match and its Euclidean distance.
          </p>
        </header>

        <DatasetUploadCard
          modelStatus={modelStatus}
          onDatasetProcessed={handleDatasetProcessed}
        />

        <div className="grid grid-cols-1 gap-6 md:grid-cols-12">
          <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs md:col-span-7">
            <div className="mb-4 border-b border-slate-100 pb-4">
              <h2 className="text-base font-semibold text-slate-900">
                Input Image
              </h2>
            </div>

            <ImageUploadCard
              file={selectedFile}
              previewUrl={previewUrl}
              disabled={isLoading}
              onFileSelect={handleFileSelect}
              onValidationError={handleValidationError}
            />

            {validationError && (
              <p
                role="alert"
                className="mt-3 rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs font-medium text-red-700"
              >
                {validationError}
              </p>
            )}

            <div className="mt-5 flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={handleRecognize}
                disabled={!selectedFile || isLoading}
                className="inline-flex flex-1 items-center justify-center gap-2 rounded-lg bg-blue-600 px-4 py-2.5 text-sm font-medium text-white transition-colors hover:bg-blue-700 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:ring-offset-2 disabled:cursor-not-allowed disabled:bg-slate-200 disabled:text-slate-500 sm:flex-initial"
              >
                {isLoading ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    Recognizing...
                  </>
                ) : (
                  <>
                    <ScanFace className="h-4 w-4" />
                    Recognize Face
                  </>
                )}
              </button>

              <button
                type="button"
                onClick={handleClear}
                disabled={!canClear || isLoading}
                className="inline-flex items-center justify-center gap-2 rounded-lg border border-slate-200 bg-white px-4 py-2.5 text-sm font-medium text-slate-700 transition-colors hover:bg-slate-50 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:ring-offset-2 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <RotateCcw className="h-4 w-4" />
                Clear
              </button>
            </div>
          </section>

          <section className="md:col-span-5">
            <RecognitionResultCard
              result={result}
              isLoading={isLoading}
              error={error}
            />
          </section>
        </div>

        <FaceVisualizationsSection
          modelStatus={modelStatus}
          onOpenVisualizations={handleOpenVisualizations}
        />

        <FaceVisualizationsModal
          isOpen={isVisualizationModalOpen}
          activeTab={visualizationTab}
          onTabChange={setVisualizationTab}
          onClose={() => setIsVisualizationModalOpen(false)}
          datasetVersion={datasetVersion}
        />
      </div>
    </main>
  );
}
