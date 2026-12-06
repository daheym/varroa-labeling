import { useEffect, useLayoutEffect, useRef, useState } from "react";
import type { Doc } from "./types";

type Props = {
  doc: Doc;
  selected: string | null;
  disabled: boolean;
  onSelect: (id: string | null) => void;
  onDecision: (id: string, confirmed: boolean) => void;
};

const previewResolution = 360;

export default function PredictionReview({ doc, selected, disabled, onSelect, onDecision }: Props) {
  const pending = doc.annotations.filter(annotation => !annotation.reviewed);
  const [view, setView] = useState<"pending" | "rejected">("pending");
  const [selectedRejected, setSelectedRejected] = useState<string | null>(null);
  const reviewing = view === "pending";
  const items = reviewing ? pending : doc.rejected_predictions;
  const index = Math.max(0, items.findIndex(annotation => annotation.id === (reviewing ? selected : selectedRejected)));
  const annotation = items[index];
  const perspective = doc.coordinate_space === "canonical" ? doc.perspective : null;
  const source = annotation
    ? `/api/images/${doc.image_id}/${perspective ? `corrected?v=${encodeURIComponent(perspective.file)}` : "file"}`
    : null;
  const cropSize = perspective?.pixels_per_mm ? Math.max(1, Math.round(12 * perspective.pixels_per_mm)) : 96;
  const canvas = useRef<HTMLCanvasElement>(null);
  const [loaded, setLoaded] = useState<{ source: string; image: HTMLImageElement | null } | null>(null);
  const currentImage = loaded?.source === source ? loaded.image : undefined;
  const x = annotation?.x;
  const y = annotation?.y;

  useEffect(() => {
    if (!source) return;
    const image = new Image();
    image.onload = () => setLoaded({ source, image });
    image.onerror = () => setLoaded({ source, image: null });
    image.src = source;
    return () => {
      image.onload = null;
      image.onerror = null;
    };
  }, [source]);

  useLayoutEffect(() => {
    if (!currentImage || x === undefined || y === undefined) return;
    const context = canvas.current?.getContext("2d");
    if (!context) return;
    context.clearRect(0, 0, previewResolution, previewResolution);
    context.imageSmoothingEnabled = false;
    context.drawImage(currentImage, x - cropSize / 2, y - cropSize / 2, cropSize, cropSize,
      0, 0, previewResolution, previewResolution);
  }, [currentImage, x, y, cropSize]);

  function decide(confirmed: boolean) {
    if (!reviewing || !annotation || disabled || !currentImage) return;
    onDecision(annotation.id, confirmed);
    onSelect(pending.length > 1 ? pending[(index + 1) % pending.length].id : null);
  }

  function navigate(offset: number) {
    const id = items[(index + offset + items.length) % items.length].id;
    if (reviewing) onSelect(id);
    else setSelectedRejected(id);
  }

  return (
    <aside className="prediction-review-panel" aria-label="Prediction close-up">
      <h2>Prediction close-up</h2>
      <div className="prediction-review-actions prediction-review-views" role="group" aria-label="Review status">
        <button type="button" aria-pressed={reviewing} onClick={() => setView("pending")}>
          Pending ({pending.length})
        </button>
        <button type="button" aria-pressed={!reviewing} onClick={() => setView("rejected")}>
          Rejected ({doc.rejected_predictions.length})
        </button>
      </div>
      <p className="prediction-review-progress-text" role="status">
        {annotation
          ? `${index + 1} of ${items.length} ${reviewing ? "awaiting review" : "rejected"}`
          : reviewing ? "No annotations awaiting review." : "No rejected predictions."}
      </p>
      {annotation && (
        <>
          <div className="prediction-closeup">
            {currentImage ? (
              <>
                <canvas ref={canvas} width={previewResolution} height={previewResolution}
                  role="img" aria-label={`Close-up centered on marker at ${annotation.x.toFixed(1)}, ${annotation.y.toFixed(1)}`} />
                <span className="prediction-closeup-target" aria-hidden="true" />
              </>
            ) : (
              <p role="status">{currentImage === null ? "Could not load the close-up." : "Loading close-up…"}</p>
            )}
          </div>
          <p>
            {annotation.source === "human" ? "Manual mark" : "Model prediction"}
            {annotation.confidence != null && ` · ${Math.round(annotation.confidence * 100)}% confidence`}
          </p>
          {reviewing && (
            <div className="prediction-review-actions">
              <button type="button" className="confirm-mite" disabled={disabled || !currentImage}
                onClick={() => decide(true)}>Confirm mite</button>
              <button type="button" disabled={disabled || !currentImage}
                onClick={() => decide(false)}>Reject</button>
            </div>
          )}
          {items.length > 1 && (
            <nav className="prediction-review-actions" aria-label={reviewing ? "Navigate unreviewed annotations" : "Navigate rejected predictions"}>
              <button type="button" disabled={disabled}
                onClick={() => navigate(-1)}>Previous</button>
              <button type="button" disabled={disabled}
                onClick={() => navigate(1)}>Next</button>
            </nav>
          )}
        </>
      )}
    </aside>
  );
}
