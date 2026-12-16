import { useEffect, useState } from 'react';
import {
  AlertCircle,
  ChevronLeft,
  ChevronRight,
  Grid2x2,
  Info,
  Loader2,
  User,
  X,
} from 'lucide-react';
import {
  getEigenfacesVisualizations,
  getMeanFaceVisualization,
} from '../services/recognitionApi';

const EIGENFACES_PER_PAGE = 24;

function formatEigenvalue(value) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return null;
  if (Math.abs(value) >= 1000) {
    return value.toLocaleString(undefined, { maximumFractionDigits: 1 });
  }
  return value.toFixed(2);
}

export default function FaceVisualizationsModal({
  isOpen,
  activeTab,
  onTabChange,
  onClose,
  datasetVersion,
}) {
  const [meanFaceState, setMeanFaceState] = useState({
    version: -1,
    data: null,
    isLoading: false,
    error: null,
  });

  const [eigenfacesState, setEigenfacesState] = useState({
    version: -1,
    page: 1,
    pagesCache: {},
    meta: null,
    isLoading: false,
    error: null,
  });

  // Reset cached visualization state whenever a new dataset is trained.
  useEffect(() => {
    setMeanFaceState({
      version: datasetVersion,
      data: null,
      isLoading: false,
      error: null,
    });
    setEigenfacesState({
      version: datasetVersion,
      page: 1,
      pagesCache: {},
      meta: null,
      isLoading: false,
      error: null,
    });
  }, [datasetVersion]);

  // Close modal on Escape key press.
  useEffect(() => {
    if (!isOpen) return;

    const handleKeyDown = (event) => {
      if (event.key === 'Escape') {
        onClose();
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => {
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [isOpen, onClose]);

  // Fetch Mean Face when Mean Face tab is active and not yet cached for current dataset.
  useEffect(() => {
    if (!isOpen || activeTab !== 'mean') return;
    if (meanFaceState.version === datasetVersion && meanFaceState.data) return;

    let isCancelled = false;
    setMeanFaceState((prev) => ({
      ...prev,
      version: datasetVersion,
      isLoading: true,
      error: null,
    }));

    getMeanFaceVisualization()
      .then((data) => {
        if (isCancelled) return;
        setMeanFaceState({
          version: datasetVersion,
          data,
          isLoading: false,
          error: null,
        });
      })
      .catch((err) => {
        if (isCancelled) return;
        setMeanFaceState({
          version: datasetVersion,
          data: null,
          isLoading: false,
          error:
            err instanceof Error
              ? err.message
              : 'Unable to load Mean Face visualization.',
        });
      });

    return () => {
      isCancelled = true;
    };
  }, [isOpen, activeTab, datasetVersion, meanFaceState.version, meanFaceState.data]);

  // Fetch current Eigenfaces page when Eigenfaces tab is active and page is not cached.
  useEffect(() => {
    if (!isOpen || activeTab !== 'eigenfaces') return;
    const currentPage = eigenfacesState.page;
    const cachedPage =
      eigenfacesState.version === datasetVersion
        ? eigenfacesState.pagesCache[currentPage]
        : null;

    if (cachedPage) return;

    let isCancelled = false;
    setEigenfacesState((prev) => ({
      ...prev,
      version: datasetVersion,
      isLoading: true,
      error: null,
    }));

    getEigenfacesVisualizations(currentPage, EIGENFACES_PER_PAGE)
      .then((response) => {
        if (isCancelled) return;
        setEigenfacesState((prev) => ({
          ...prev,
          version: datasetVersion,
          isLoading: false,
          error: null,
          meta: {
            datasetName: response.datasetName,
            width: response.width,
            height: response.height,
            totalEigenfaces: response.totalEigenfaces,
            totalPages: response.totalPages,
          },
          pagesCache: {
            ...(prev.version === datasetVersion ? prev.pagesCache : {}),
            [response.page]: response.eigenfaces,
          },
        }));
      })
      .catch((err) => {
        if (isCancelled) return;
        setEigenfacesState((prev) => ({
          ...prev,
          version: datasetVersion,
          isLoading: false,
          error:
            err instanceof Error
              ? err.message
              : 'Unable to load Eigenfaces visualizations.',
        }));
      });

    return () => {
      isCancelled = true;
    };
  }, [
    isOpen,
    activeTab,
    datasetVersion,
    eigenfacesState.page,
    eigenfacesState.version,
    eigenfacesState.pagesCache,
  ]);

  if (!isOpen) return null;

  const currentEigenfaces =
    eigenfacesState.version === datasetVersion
      ? eigenfacesState.pagesCache[eigenfacesState.page] || []
      : [];
  const totalPages = eigenfacesState.meta?.totalPages ?? 1;
  const totalEigenfaces = eigenfacesState.meta?.totalEigenfaces ?? 0;

  const handlePageChange = (nextPage) => {
    if (nextPage < 1 || nextPage > totalPages || eigenfacesState.isLoading) {
      return;
    }
    setEigenfacesState((prev) => ({
      ...prev,
      page: nextPage,
    }));
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4 backdrop-blur-[1px]"
      role="dialog"
      aria-modal="true"
      aria-labelledby="face-visualizations-modal-title"
      onClick={(event) => {
        if (event.target === event.currentTarget) {
          onClose();
        }
      }}
    >
      <div className="flex max-h-[90vh] w-full max-w-4xl flex-col overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xl">
        {/* Modal Header */}
        <div className="flex items-center justify-between border-b border-slate-200 px-6 py-4">
          <h2
            id="face-visualizations-modal-title"
            className="text-lg font-semibold text-slate-900"
          >
            Face Visualizations
          </h2>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close modal"
            className="rounded-lg p-1.5 text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-700 focus:outline-none focus:ring-2 focus:ring-blue-500"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Tabs */}
        <div
          role="tablist"
          aria-label="Visualization views"
          className="flex border-b border-slate-200 bg-slate-50/60 px-6"
        >
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'mean'}
            onClick={() => onTabChange('mean')}
            className={`inline-flex items-center gap-2 border-b-2 px-4 py-3 text-sm font-medium transition-colors ${
              activeTab === 'mean'
                ? 'border-blue-600 text-blue-600'
                : 'border-transparent text-slate-600 hover:text-slate-900'
            }`}
          >
            <User className="h-4 w-4" />
            Mean Face
          </button>

          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'eigenfaces'}
            onClick={() => onTabChange('eigenfaces')}
            className={`inline-flex items-center gap-2 border-b-2 px-4 py-3 text-sm font-medium transition-colors ${
              activeTab === 'eigenfaces'
                ? 'border-blue-600 text-blue-600'
                : 'border-transparent text-slate-600 hover:text-slate-900'
            }`}
          >
            <Grid2x2 className="h-4 w-4" />
            Eigenfaces
          </button>
        </div>

        {/* Modal Body */}
        <div className="flex-1 overflow-y-auto p-6">
          {activeTab === 'mean' ? (
            meanFaceState.isLoading ? (
              <div className="flex flex-col items-center justify-center py-16 text-center">
                <Loader2 className="h-8 w-8 animate-spin text-blue-600" />
                <p className="mt-3 text-sm font-medium text-slate-700">
                  Loading Mean Face...
                </p>
              </div>
            ) : meanFaceState.error ? (
              <div
                role="alert"
                className="flex items-start gap-3 rounded-lg border border-red-200 bg-red-50/70 p-4"
              >
                <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-red-600" />
                <div>
                  <h3 className="text-sm font-medium text-red-900">
                    Mean Face Unavailable
                  </h3>
                  <p className="mt-1 text-sm text-red-700">
                    {meanFaceState.error}
                  </p>
                </div>
              </div>
            ) : meanFaceState.data ? (
              <div className="grid grid-cols-1 items-center gap-6 md:grid-cols-12">
                <div className="flex items-center justify-center rounded-xl border border-slate-200 bg-slate-50 p-6 md:col-span-5">
                  <img
                    src={meanFaceState.data.image}
                    alt="Mean Face generated from training dataset"
                    className="h-64 w-auto rounded-lg border border-slate-200 bg-white object-contain shadow-xs"
                  />
                </div>

                <div className="space-y-4 md:col-span-7">
                  <div className="grid grid-cols-2 gap-3">
                    <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-4">
                      <p className="text-xs font-medium uppercase tracking-wider text-slate-500">
                        Image Dimensions
                      </p>
                      <p className="mt-1.5 font-mono text-lg font-semibold text-slate-900">
                        {meanFaceState.data.width} &times;{' '}
                        {meanFaceState.data.height} px
                      </p>
                    </div>

                    <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-4">
                      <p className="text-xs font-medium uppercase tracking-wider text-slate-500">
                        Training Images Used
                      </p>
                      <p className="mt-1.5 font-mono text-lg font-semibold text-slate-900">
                        {meanFaceState.data.trainImages}
                      </p>
                    </div>
                  </div>

                  {meanFaceState.data.datasetName && (
                    <div className="rounded-lg border border-slate-200 bg-slate-50/70 px-4 py-3 text-xs text-slate-600">
                      Active dataset:{' '}
                      <span className="font-semibold text-slate-900">
                        {meanFaceState.data.datasetName}
                      </span>
                    </div>
                  )}

                  <div className="flex items-start gap-2.5 rounded-lg border border-blue-100 bg-blue-50/60 p-4 text-sm text-slate-700">
                    <Info className="mt-0.5 h-4 w-4 shrink-0 text-blue-600" />
                    <p>
                      This is the average face calculated across all training
                      images in the dataset. Every training and test image is
                      centered by subtracting this mean face prior to PCA
                      projection.
                    </p>
                  </div>
                </div>
              </div>
            ) : (
              <p className="py-12 text-center text-sm text-slate-500">
                Mean face visualization is not available yet.
              </p>
            )
          ) : eigenfacesState.isLoading ? (
            <div className="flex flex-col items-center justify-center py-16 text-center">
              <Loader2 className="h-8 w-8 animate-spin text-blue-600" />
              <p className="mt-3 text-sm font-medium text-slate-700">
                Loading Eigenfaces...
              </p>
            </div>
          ) : eigenfacesState.error ? (
            <div
              role="alert"
              className="flex items-start gap-3 rounded-lg border border-red-200 bg-red-50/70 p-4"
            >
              <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-red-600" />
              <div>
                <h3 className="text-sm font-medium text-red-900">
                  Eigenfaces Unavailable
                </h3>
                <p className="mt-1 text-sm text-red-700">
                  {eigenfacesState.error}
                </p>
              </div>
            </div>
          ) : currentEigenfaces.length > 0 ? (
            <div>
              <div className="mb-4 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
                <span>
                  Showing{' '}
                  <span className="font-semibold text-slate-900">
                    {currentEigenfaces[0].index}&ndash;
                    {currentEigenfaces[currentEigenfaces.length - 1].index}
                  </span>{' '}
                  of{' '}
                  <span className="font-semibold text-slate-900">
                    {totalEigenfaces}
                  </span>{' '}
                  selected eigenfaces ({eigenfacesState.meta?.width} &times;{' '}
                  {eigenfacesState.meta?.height} px)
                </span>
                <span>Principal components ordered by explained variance</span>
              </div>

              <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-4">
                {currentEigenfaces.map((item) => {
                  const formattedEigenvalue = formatEigenvalue(item.eigenvalue);
                  return (
                    <div
                      key={item.index}
                      className="flex flex-col overflow-hidden rounded-lg border border-slate-200 bg-slate-50/60"
                    >
                      <div className="flex h-36 items-center justify-center bg-slate-900/5 p-2">
                        <img
                          src={item.image}
                          alt={item.label}
                          className="h-full w-full object-contain"
                        />
                      </div>
                      <div className="border-t border-slate-200 bg-white px-3 py-2.5">
                        <p className="text-xs font-semibold text-slate-900">
                          {item.label}
                        </p>
                        {typeof item.explained_variance_percent === 'number' && (
                          <p className="mt-0.5 text-[11px] font-medium text-blue-600">
                            {item.explained_variance_percent.toFixed(2)}%
                            variance
                          </p>
                        )}
                        {formattedEigenvalue && (
                          <p className="mt-0.5 font-mono text-[11px] text-slate-500">
                            &lambda; = {formattedEigenvalue}
                          </p>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>

              {totalPages > 1 && (
                <div className="mt-6 flex items-center justify-between border-t border-slate-200 pt-4">
                  <button
                    type="button"
                    onClick={() => handlePageChange(eigenfacesState.page - 1)}
                    disabled={eigenfacesState.page <= 1}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    <ChevronLeft className="h-4 w-4" />
                    Previous
                  </button>

                  <span className="text-xs font-medium text-slate-600">
                    Page {eigenfacesState.page} of {totalPages}
                  </span>

                  <button
                    type="button"
                    onClick={() => handlePageChange(eigenfacesState.page + 1)}
                    disabled={eigenfacesState.page >= totalPages}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    Next
                    <ChevronRight className="h-4 w-4" />
                  </button>
                </div>
              )}
            </div>
          ) : (
            <p className="py-12 text-center text-sm text-slate-500">
              No eigenfaces are available to display.
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
