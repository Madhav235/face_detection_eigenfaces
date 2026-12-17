import {
  AlertCircle,
  Loader2,
  Ruler,
  ScanFace,
  UserCheck,
  UserX,
} from 'lucide-react';

function formatDistance(distance) {
  if (typeof distance !== 'number' || !Number.isFinite(distance)) {
    return '—';
  }
  return distance.toFixed(4);
}

export default function RecognitionResultCard({ result, isLoading, error }) {
  const isUnknown =
    result && String(result.identity).trim().toLowerCase() === 'unknown';

  return (
    <div className="flex h-full flex-col rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
      <div className="mb-5 flex items-center justify-between border-b border-slate-100 pb-4">
        <h2 className="text-base font-semibold text-slate-900">
          Recognition Result
        </h2>
        {result && !isLoading && !error && (
          <span
            className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-medium ${
              isUnknown
                ? 'bg-amber-50 text-amber-700'
                : 'bg-blue-50 text-blue-700'
            }`}
          >
            {isUnknown ? 'Unknown Person' : 'Match Found'}
          </span>
        )}
      </div>

      {isLoading ? (
        <div className="flex flex-1 flex-col items-center justify-center py-12 text-center">
          <Loader2 className="h-8 w-8 animate-spin text-blue-600" />
          <p className="mt-3 text-sm font-medium text-slate-800">
            Recognizing face...
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Projecting image onto Eigenfaces subspace
          </p>
        </div>
      ) : error ? (
        <div
          role="alert"
          className="flex flex-1 flex-col justify-center rounded-lg border border-red-200 bg-red-50/70 p-4"
        >
          <div className="flex items-start gap-3">
            <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-red-600" />
            <div>
              <h3 className="text-sm font-medium text-red-900">
                Recognition Error
              </h3>
              <p className="mt-1 text-sm text-red-700">{error}</p>
            </div>
          </div>
        </div>
      ) : result ? (
        <div className="flex flex-1 flex-col justify-center space-y-4">
          <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-4">
            <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-slate-500">
              {isUnknown ? (
                <UserX className="h-4 w-4 text-amber-600" />
              ) : (
                <UserCheck className="h-4 w-4 text-blue-600" />
              )}
              Predicted Identity
            </div>
            <p
              className={`mt-2 text-2xl font-semibold tracking-tight ${
                isUnknown ? 'text-amber-700' : 'text-slate-900'
              }`}
            >
              {result.identity}
            </p>
          </div>

          <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-4">
            <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-slate-500">
              <Ruler className="h-4 w-4 text-blue-600" />
              Euclidean Distance
            </div>
            <p className="mt-2 font-mono text-xl font-semibold text-slate-900">
              {formatDistance(result.euclideanDistance)}
            </p>
            <p className="mt-1 text-xs text-slate-500">
              {typeof result.threshold === 'number'
                ? isUnknown
                  ? `Distance exceeds calibrated threshold (${formatDistance(result.threshold)}).`
                  : `Within calibrated threshold (${formatDistance(result.threshold)}).`
                : 'Lower distance indicates a closer match in Eigenface space.'}
            </p>
          </div>
        </div>
      ) : (
        <div className="flex flex-1 flex-col items-center justify-center py-12 text-center">
          <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-full bg-slate-100 text-slate-400">
            <ScanFace className="h-6 w-6" />
          </div>
          <p className="text-sm font-medium text-slate-700">
            No recognition result yet
          </p>
          <p className="mt-1 max-w-xs text-xs text-slate-500">
            Upload a face image and click &ldquo;Recognize Face&rdquo; to view
            the predicted identity and Euclidean distance.
          </p>
        </div>
      )}
    </div>
  );
}
