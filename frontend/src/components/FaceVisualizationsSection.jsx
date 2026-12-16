import { Eye, Grid2x2, User } from 'lucide-react';

export default function FaceVisualizationsSection({
  modelStatus,
  onOpenVisualizations,
}) {
  const isModelReady = Boolean(modelStatus?.modelInitialized);

  return (
    <section className="mt-6 rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-start gap-2.5">
          <Eye className="mt-0.5 h-5 w-5 shrink-0 text-blue-600" />
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Face Visualizations
            </h2>
            <p className="mt-0.5 text-xs text-slate-500">
              {isModelReady
                ? `Inspect the Mean Face and ${modelStatus.eigenfacesComponents} selected Eigenfaces computed from "${modelStatus.datasetName || 'the active dataset'}".`
                : 'Upload and process a dataset folder above to explore the generated Mean Face and Eigenfaces.'}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={() => onOpenVisualizations('mean')}
            className="inline-flex items-center justify-center gap-2 rounded-lg border border-slate-200 bg-white px-4 py-2.5 text-sm font-medium text-slate-700 transition-colors hover:border-blue-300 hover:bg-blue-50/60 hover:text-blue-700 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:ring-offset-2"
          >
            <User className="h-4 w-4 text-blue-600" />
            View Mean Face
          </button>

          <button
            type="button"
            onClick={() => onOpenVisualizations('eigenfaces')}
            className="inline-flex items-center justify-center gap-2 rounded-lg bg-blue-600 px-4 py-2.5 text-sm font-medium text-white transition-colors hover:bg-blue-700 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:ring-offset-2"
          >
            <Grid2x2 className="h-4 w-4" />
            View Eigenfaces
          </button>
        </div>
      </div>
    </section>
  );
}
