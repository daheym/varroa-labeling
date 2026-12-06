import io
import json
import os
import uuid
import threading
import logging
import shutil
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryFile

from PIL import Image, ImageOps
from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from .models import Document, Candidates, Corners, Effort, PredictionRequest, PredictionJobRequest, ResetConfirmation
from .detector import (
    DetectorUnavailable,
    PredictionFailed,
    TrainingAlreadyRunning,
    UnknownModel,
    configured_detector,
)
from .perspective import build_transform, transform_points, normalize_image
from .exchange import bind_donation_workspace, validate_donation_source
from . import inspection
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal

NORMALIZATION = json.loads(Path(os.environ.get('VARROA_NORMALIZATION_CONFIG',
    Path(__file__).resolve().parents[2] / 'normalization.json')).read_text('utf-8'))

DONATION_ENVIRONMENT = os.environ.get('VARROA_DONATION_ENVIRONMENT')
DATA_DIR = os.environ.get('VARROA_DATA_DIR')
if DONATION_ENVIRONMENT is not None and not DATA_DIR:
    raise ValueError("Set a dedicated VARROA_DATA_DIR for a scoped donation workspace")
ROOT = Path(DATA_DIR) if DATA_DIR is not None else Path(__file__).resolve().parents[2] / 'data'
bind_donation_workspace(ROOT, DONATION_ENVIRONMENT)
for folder in ('images', 'corrected', 'annotations'):
    (ROOT / folder).mkdir(parents=True, exist_ok=True)


@asynccontextmanager
async def lifespan(_app):
    for marker in (ROOT / 'review' / 'annotations').glob('*.promoting'):
        finish_promotion(marker)
    yield


app = FastAPI(title='Varroa annotation API', lifespan=lifespan)
lock = threading.RLock()
detector = configured_detector(NORMALIZATION)
prediction_jobs = {}
prediction_lock = threading.Lock()


class QualityReview(BaseModel):
    model_config = ConfigDict(extra='forbid')
    run_id: str
    item_id: str
    reason: Literal['not_mite'] | None
    expected_annotation_id: str | None = None


class ConfirmMite(BaseModel):
    model_config = ConfigDict(extra='forbid')
    run_id: str
    item_id: str


class PredictionReview(ConfirmMite):
    decision: Literal['not_mite'] | None
    expected_annotation_id: str | None = None


def inspection_root():
    return Path(getattr(detector, 'training_root', os.environ.get(
        'VARROA_TRAINING_ROOT', Path(__file__).resolve().parents[3] / 'varroa-training')))


@app.get('/api/inspection/runs')
def inspection_runs():
    return [{key: value for key, value in run.items() if key != 'path'}
            for run in inspection.runs(inspection_root())]


@app.post('/api/inspection/runs/{run_id}/build')
def build_inspection(run_id: str):
    python = getattr(detector, 'python', None)
    if python is None:
        raise HTTPException(503, 'Training Python is unavailable')
    with lock:
        inspection.build(inspection_root(), python, run_id)
    return {'ready': True}


@app.get('/api/inspection/runs/{run_id}')
def inspection_run(run_id: str):
    result = inspection.payload(inspection_root(), run_id)
    result['tile_layouts'] = inspection.tile_layouts(inspection_root(), run_id)
    size = result.get('crop_size', 96)
    for item in result['items']:
        # Match Pillow's saved crop origin, including ties-to-even rounding.
        item['crop_bounds'] = dict(x=round(item['x'] - size / 2), y=round(item['y'] - size / 2),
                                   width=size, height=size)
    with lock:
        result['reviews'] = inspection.read_reviews(ROOT, result['items'])
        result['confirmed_predictions'] = inspection.confirmed_predictions(inspection_root(), run_id, result['items'], read)
        result['prediction_reviews'] = inspection.read_prediction_reviews(ROOT, inspection_root(), run_id)
        result['annotation_states'] = inspection.annotation_states(ROOT, result['items'], read)
    return result


@app.get('/api/inspection/runs/{run_id}/crops/{filename}')
def inspection_crop(run_id: str, filename: str):
    directory = (inspection.run_path(inspection_root(), run_id) / 'inspection' / 'crops').resolve()
    target = (directory / filename).resolve()
    if target.parent != directory or target.suffix != '.jpg' or not target.is_file():
        raise HTTPException(404, 'Unknown crop')
    return FileResponse(target)


@app.get('/api/images/{image_id}/tiles')
def image_tiles(image_id: str):
    with lock:
        return inspection.latest_tile_context(inspection_root(), read(image_id))


@app.put('/api/inspection/review')
def inspection_review(review: QualityReview):
    with lock:
        result = inspection.save_review(ROOT, inspection_root(), review.run_id,
                                        review.item_id, review.reason, read, write, validate_points,
                                        review.expected_annotation_id)
        items = inspection.payload(inspection_root(), review.run_id)['items']
        result['annotation_states'] = inspection.annotation_states(ROOT, items, read)
        result['confirmed_predictions'] = inspection.confirmed_predictions(inspection_root(), review.run_id, items, read)
        return result


@app.post('/api/inspection/confirm-mite')
def inspection_confirm_mite(request: ConfirmMite):
    with lock:
        result = inspection.confirm_mite(ROOT, inspection_root(), request.run_id,
                                        request.item_id, read, write, validate_points)
        result['confirmed_predictions'] = inspection.confirmed_predictions(
            inspection_root(), request.run_id, inspection.payload(inspection_root(), request.run_id)['items'], read)
        result['prediction_reviews'] = inspection.save_prediction_review(
            ROOT, inspection_root(), request.run_id, request.item_id, None)
        result['annotation_states'] = inspection.annotation_states(
            ROOT, inspection.payload(inspection_root(), request.run_id)['items'], read)
        return result


@app.put('/api/inspection/prediction-review')
def inspection_prediction_review(request: PredictionReview):
    with lock:
        result = inspection.review_prediction(ROOT, inspection_root(), request.run_id, request.item_id,
                                               request.decision, request.expected_annotation_id, read, write)
        items = inspection.payload(inspection_root(), request.run_id)['items']
        result['annotation_states'] = inspection.annotation_states(ROOT, items, read)
        result['confirmed_predictions'] = inspection.confirmed_predictions(inspection_root(), request.run_id, items, read)
        return result


def path(image_id):
    try:
        uuid.UUID(image_id)
    except ValueError:
        raise HTTPException(404, 'Unknown image')
    relative = Path('annotations') / f'{image_id}.json'
    training_path = ROOT / relative
    review_path = ROOT / 'review' / relative
    return review_path if not training_path.is_file() and review_path.is_file() else training_path


def storage_root(doc):
    return ROOT / 'review' if doc.review_only else ROOT


def read_document(p, review_only=False):
    doc = Document.model_validate_json(p.read_text('utf-8'))
    doc.review_only = review_only
    return doc


def read(image_id):
    with lock:
        p = path(image_id)
        if not p.is_file():
            raise HTTPException(404, 'Unknown image')
        return read_document(p, review_only=p.parent.parent == ROOT / 'review')


def write(doc):
    p = storage_root(doc) / 'annotations' / f'{doc.image_id}.json'
    temporary = p.with_suffix('.tmp')
    # The sibling trainer reads these files with a strict schema.
    temporary.write_text(doc.model_dump_json(indent=2, exclude={'review_only'}), encoding='utf-8')
    temporary.replace(p)


def training_documents():
    return [read_document(p) for p in (ROOT / 'annotations').glob('*.json')]


def documents():
    training = training_documents()
    training_ids = {doc.image_id for doc in training}
    return training + [read_document(p, review_only=True)
                       for p in (ROOT / 'review' / 'annotations').glob('*.json')
                       if p.stem not in training_ids]


def validate_points(doc):
    points = doc.annotations + doc.rejected_predictions
    if len({p.id for p in points}) != len(points):
        raise HTTPException(422, 'Annotation IDs must be unique')
    width, height = doc.original_width, doc.original_height
    if doc.coordinate_space == 'canonical':
        if not doc.perspective or doc.perspective.get('version') != 1:
            raise HTTPException(422, 'Canonical coordinates require physical normalization')
        width, height = doc.perspective['output_width'], doc.perspective['output_height']
    if any(not (0 <= p.x < width and 0 <= p.y < height) for p in points):
        raise HTTPException(422, 'Coordinates outside analysis image; region excludes annotations. Original document preserved.')


@app.get('/api/normalization')
def normalization_config():
    return NORMALIZATION


@app.get('/api/images')
def images():
    with lock:
        return documents()


def reset_document(doc):
    root = storage_root(doc)
    history = root / 'history'
    history.mkdir(exist_ok=True)
    (history / f'{doc.image_id}-{uuid.uuid4()}.json').write_text(doc.model_dump_json(indent=2), encoding='utf-8')
    baseline = root / 'prediction_history' / f'{doc.image_id}.json'
    if baseline.exists():
        baseline.replace(history / f'{doc.image_id}-predictions-{uuid.uuid4()}.json')
    before = root / 'prediction_history' / f'{doc.image_id}.before.json'
    if before.exists():
        before.replace(history / f'{doc.image_id}-before-{uuid.uuid4()}.json')
    doc.review_complete = False
    doc.annotations = []
    doc.rejected_predictions = []
    doc.model_version = None
    doc.effort = Effort()
    write(doc)
    recovery = root / 'annotation_reviews' / f'{doc.image_id}.json'
    if recovery.exists():
        recovery.replace(history / f'{doc.image_id}-overview-recovery-{uuid.uuid4()}.json')
    return doc


@app.post('/api/annotations/reset-all')
def reset_all(payload: ResetConfirmation):
    with lock:
        # Validate all documents before starting the destructive writes.
        all_documents = documents()
        for doc in all_documents:
            reset_document(doc)
        return {'reset_images': len(all_documents)}


@app.post('/api/images/{image_id}/annotations/reset')
def reset_image(image_id: str):
    with lock:
        return reset_document(read(image_id))


@app.post('/api/images/{image_id}/predictions/discard-unreviewed')
def discard_unreviewed_predictions(image_id: str):
    with prediction_lock, lock:
        doc = read(image_id)
        if prediction_jobs.get(image_id, {}).get('state') == 'running':
            raise HTTPException(409, 'Wait for prediction to finish before discarding results')
        retained = [a for a in doc.annotations if a.source != 'model' or a.reviewed]
        release_batch = not any(a.source == 'model' for a in retained + doc.rejected_predictions)
        if len(retained) == len(doc.annotations) and not (release_batch and doc.model_version):
            return doc
        root = storage_root(doc)
        history = root / 'history'
        history.mkdir(exist_ok=True)
        (history / f'{image_id}-discard-{uuid.uuid4()}.json').write_text(
            doc.model_dump_json(indent=2), encoding='utf-8')
        doc.annotations = retained
        if release_batch:
            doc.model_version = None
            before = root / 'prediction_history' / f'{image_id}.before.json'
            if before.exists():
                previous = Document.model_validate_json(before.read_text('utf-8'))
                # Restore completion only when the pre-prediction document is
                # otherwise unchanged. Never overwrite edits made since inference.
                exclude = {'review_complete', 'model_version', 'review_only'}
                if doc.model_dump(exclude=exclude) == previous.model_dump(exclude=exclude):
                    doc.review_complete = previous.review_complete
            for suffix in ('.json', '.before.json'):
                artifact = root / 'prediction_history' / f'{image_id}{suffix}'
                if artifact.exists():
                    artifact.replace(history / f'{image_id}-discard-{uuid.uuid4()}{suffix}')
        write(doc)
        return doc


@app.post('/api/images')
def upload(file: UploadFile, purpose: Literal['training', 'review'] = Form('training')):
    with lock:
        return store_image(file.file, file.filename or 'Image', str(uuid.uuid4()), purpose == 'review')


def store_image(stream, filename, image_id, review_only, expected_size=None, corners=None, *, sanitize=False,
                saved_annotations=(), saved_canvas=None):
    root = ROOT / 'review' if review_only else ROOT
    for folder in ('images', 'corrected', 'annotations'):
        (root / folder).mkdir(parents=True, exist_ok=True)
    original = root / 'images' / f'{image_id}.original'
    size = 0
    complete = False
    try:
        # Donation imports keep only decoded pixels in the workspace.
        with (TemporaryFile(dir=root) if sanitize else original.open('w+b')) as out:
            while chunk := stream.read(1024 * 1024):
                size += len(chunk)
                if size > 200 * 1024 * 1024:
                    raise HTTPException(413, 'Maximum upload is 200 MB')
                out.write(chunk)
            try:
                with Image.open(out) as source:
                    if source.format not in ('JPEG', 'PNG'):
                        raise HTTPException(415, 'Only JPEG and PNG are supported')
                    oriented = ImageOps.exif_transpose(source).convert('RGB')
            except (OSError, Image.DecompressionBombError) as exc:
                raise HTTPException(415, 'Invalid or unsupported image') from exc
        width, height = oriented.size
        if expected_size is not None and (width, height) != expected_size:
            raise HTTPException(422, 'Image dimensions differ from the review bundle')
        normalized = root / 'images' / f'{image_id}.png'
        if sanitize:
            oriented.info.clear()
        oriented.save(normalized)
        if sanitize:
            shutil.copyfile(normalized, original)
        doc = Document(image_id=image_id, filename=filename, original_width=width, original_height=height,
                       review_only=review_only)
        if corners is not None:
            correct_document(doc, corners)
        if saved_annotations:
            place_donation_annotations(doc, saved_annotations, saved_canvas)
            validate_points(doc)
        write(doc)
        complete = True
        return doc
    finally:
        if not complete:
            for artifact in image_artifacts(root, image_id):
                artifact.unlink(missing_ok=True)


@app.get('/api/images/{image_id}')
def document(image_id: str):
    return read(image_id)


def image_artifacts(root, image_id):
    yield root / 'images' / f'{image_id}.original'
    yield root / 'images' / f'{image_id}.png'
    yield root / 'prediction_history' / f'{image_id}.json'
    yield root / 'prediction_history' / f'{image_id}.before.json'
    yield root / 'annotation_reviews' / f'{image_id}.json'
    yield root / 'annotation_reviews' / f'{image_id}.tmp'
    yield from (root / 'corrected').glob(f'{image_id}-*.png')
    yield from (root / 'history').glob(f'{image_id}-*.json')
    yield root / 'annotations' / f'{image_id}.tmp'
    yield root / 'annotations' / f'{image_id}.json'


def finish_promotion(marker):
    image_id = marker.stem
    review_root = marker.parent.parent
    committed = (ROOT / 'annotations' / f'{image_id}.json').is_file()
    for source in image_artifacts(review_root, image_id):
        if committed:
            source.unlink(missing_ok=True)
        elif source.is_file() and source.suffix != '.tmp':
            target = ROOT / source.relative_to(review_root)
            target.unlink(missing_ok=True)
            target.with_suffix(target.suffix + '.promoting').unlink(missing_ok=True)
    marker.unlink()


@app.post('/api/images/{image_id}/promote')
def promote_image(image_id: str):
    with prediction_lock, lock:
        doc = read(image_id)
        if not doc.review_only:
            return doc
        if prediction_jobs.get(image_id, {}).get('state') == 'running':
            raise HTTPException(409, 'Wait for prediction to finish before adding this image to training')
        if detector.training_status().get('state') == 'running':
            raise HTTPException(409, 'Wait for the current training run to finish')
        if (not doc.review_complete or doc.coordinate_space != 'canonical' or not doc.perspective
                or any(not point.reviewed for point in doc.annotations)):
            raise HTTPException(409, 'Generate physical correction and complete the full image review first')
        review_root = storage_root(doc)
        required = [review_root / 'images' / f'{image_id}{suffix}' for suffix in ('.original', '.png')]
        required.append(review_root / 'corrected' / doc.perspective['file'])
        if any(not artifact.is_file() for artifact in required):
            raise HTTPException(409, 'The review image or its corrected file is missing')

        # Stage under names the trainer ignores, then publish the document last.
        # Keep the review copy and a recovery marker until publication succeeds.
        marker = review_root / 'annotations' / f'{image_id}.promoting'
        try:
            if marker.exists():
                finish_promotion(marker)
            transfers = [(source, ROOT / source.relative_to(review_root))
                         for source in image_artifacts(review_root, image_id)
                         if source.is_file() and source.suffix != '.tmp']
            if any(target.exists() for _, target in transfers):
                raise HTTPException(409, 'A training file already uses this image ID')
            marker.touch(exist_ok=False)
            staged = []
            for source, target in transfers:
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_suffix(target.suffix + '.promoting')
                staged.append((temporary, target))
                shutil.copyfile(source, temporary)
            for temporary, target in staged:
                temporary.replace(target)
        except OSError as exc:
            if marker.is_file():
                try:
                    finish_promotion(marker)
                except OSError:
                    logging.getLogger(__name__).exception('Could not recover promotion of %s', image_id)
            raise HTTPException(500, 'Could not save the image in the training dataset') from exc

        try:
            finish_promotion(marker)
        except OSError:
            logging.getLogger(__name__).exception('Could not remove promoted review files for %s', image_id)
        doc.review_only = False
        return doc


@app.delete('/api/images/{image_id}')
def delete_image(image_id: str):
    with lock:
        read(image_id)
        marker = ROOT / 'review' / 'annotations' / f'{image_id}.promoting'
        if marker.is_file():
            finish_promotion(marker)
        for root in (ROOT / 'review', ROOT):
            for artifact in image_artifacts(root, image_id):
                if artifact.is_file() or artifact.is_symlink():
                    artifact.unlink(missing_ok=True)
        return {'deleted_image_id': image_id}


@app.get('/api/images/{image_id}/file')
def image_file(image_id: str):
    doc = read(image_id)
    return FileResponse(storage_root(doc) / 'images' / f'{image_id}.png')


@app.get('/api/images/{image_id}/original')
def original_file(image_id: str):
    doc = read(image_id)
    return FileResponse(storage_root(doc) / 'images' / f'{image_id}.original', filename=doc.filename)


@app.put('/api/images/{image_id}/annotations')
def save(image_id: str, doc: Document):
    with lock:
        old = read(image_id)
        if (doc.image_id, doc.original_width, doc.original_height, doc.filename) != (old.image_id, old.original_width, old.original_height, old.filename):
            raise HTTPException(422, 'Image metadata is immutable')
        if doc.coordinate_space != old.coordinate_space or doc.perspective != old.perspective:
            raise HTTPException(409, 'Stale coordinate space or transform; reload image')
        # Original-space documents can be reviewed without physical normalization.
        old_points = {a.id: a for a in old.annotations + old.rejected_predictions}
        for a in doc.annotations + doc.rejected_predictions:
            previous = old_points.get(a.id)
            if previous and previous.source == 'model':
                if (a.source, a.confidence, a.model_version) != (previous.source, previous.confidence, previous.model_version):
                    raise HTTPException(422, 'Model provenance is immutable')
                if (a.x, a.y) != (previous.x, previous.y):
                    a.reviewed = True
                    a.bbox = None  # A point correction invalidates the original detection box.
        if doc.review_complete and any(not a.reviewed for a in doc.annotations):
            raise HTTPException(422, 'Unreviewed predictions remain')
        doc.perspective = old.perspective
        doc.review_only = old.review_only
        validate_points(doc)
        write(doc)
        return doc


@app.post('/api/images/{image_id}/candidates')
def candidates(image_id: str, payload: Candidates):
    with lock:
        doc = read(image_id)
        root = storage_root(doc)
        if doc.model_version is not None:
            raise HTTPException(409, 'This image already has a prediction batch')
        if doc.coordinate_space != 'canonical' or payload.perspective_file != doc.perspective['file']:
            raise HTTPException(409, 'Candidates must reference the current canonical perspective_file')
        before = doc.model_dump_json(indent=2)
        for p in payload.annotations:
            if p.confidence is None:
                raise HTTPException(422, "Model predictions require confidence")
            p.source = 'model'
            p.reviewed = False
            p.model_version = payload.model_version
        doc.review_complete = False
        doc.annotations.extend(payload.annotations)
        doc.model_version = payload.model_version
        validate_points(doc)
        from .exchange import annotation_document
        from .interchange import dump, AnnotationFile
        with Image.open(root / 'images' / f'{image_id}.original') as image:
            filename = image_id + ('.jpg' if image.format == 'JPEG' else '.png')
        baseline = annotation_document(doc, filename)
        ids = {p.id for p in payload.annotations}
        baseline['annotations'] = [a for a in baseline['annotations'] if a['id'] in ids]
        try:
            dump(root / 'prediction_history' / f'{image_id}.json', baseline, AnnotationFile)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        (root / 'prediction_history' / f'{image_id}.before.json').write_text(before, encoding='utf-8')
        write(doc)
        return doc


@app.post('/api/images/{image_id}/perspective')
def perspective(image_id: str, payload: Corners):
    with lock:
        doc = read(image_id)
        before = path(image_id).read_text('utf-8')
        correct_document(doc, payload)
        archive = storage_root(doc) / 'history'
        archive.mkdir(exist_ok=True)
        (archive / f'{image_id}-{uuid.uuid4()}.json').write_text(before, encoding='utf-8')
        write(doc)
        return doc


def correct_document(doc, payload):
    profile = NORMALIZATION['board_profiles'].get(payload.board_profile) if payload.board_profile else None
    if payload.board_profile and not profile:
        raise HTTPException(422, 'Unknown board profile')
    width_mm = payload.physical_width_mm if payload.physical_width_mm is not None else (profile or {}).get('physical_width_mm')
    height_mm = payload.physical_height_mm if payload.physical_height_mm is not None else (profile or {}).get('physical_height_mm')
    if width_mm is None or height_mm is None:
        raise HTTPException(422, 'Choose a board profile or provide physical width and height in mm')
    try:
        metadata = build_transform([[p.x, p.y] for p in payload.corners], doc.original_width,
            doc.original_height, width_mm, height_mm, NORMALIZATION['pixels_per_mm'],
            NORMALIZATION['min_source_scale_ratio'], NORMALIZATION['quality_policy'])
        points = doc.annotations + doc.rejected_predictions
        coordinates = [[p.x, p.y] for p in points]
        if doc.coordinate_space == 'canonical':
            coordinates = transform_points(coordinates, doc.perspective['inverse_homography'])
        coordinates = transform_points(coordinates, metadata['homography'])
        for point, (x, y) in zip(points, coordinates):
            point.x, point.y = x, y
        doc.coordinate_space = 'canonical'
        doc.perspective = metadata
        validate_points(doc)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    root = storage_root(doc)
    with Image.open(root / 'images' / f'{doc.image_id}.png') as image:
        corrected = normalize_image(image, metadata)
    name = f'{doc.image_id}-{uuid.uuid4()}.png'
    corrected.save(root / 'corrected' / name)
    doc.perspective.update(file=name, board_profile=payload.board_profile)


@app.get('/api/images/{image_id}/corrected')
def corrected_file(image_id: str):
    doc = read(image_id)
    if not doc.perspective:
        raise HTTPException(404, 'No corrected image')
    return FileResponse(storage_root(doc) / 'corrected' / doc.perspective['file'])


@app.get('/api/images/{image_id}/export')
def export(image_id: str):
    doc = read(image_id)
    if doc.review_only:
        raise HTTPException(409, 'Add this reviewed image to training before ground-truth export')
    if doc.coordinate_space != 'canonical':
        raise HTTPException(409, 'Normalize physical region before training export')
    if any(not p.reviewed for p in doc.annotations):
        raise HTTPException(409, 'Review all annotations before ground-truth export')
    return doc


@app.get('/api/models')
def models():
    available = detector.models()
    status = getattr(detector, 'status', 'ready' if available else 'unconfigured')
    if available:
        status = 'ready'
    elif status == 'ready':
        status = 'no_compatible_models'
    return {'models': available, 'status': status}


@app.get('/api/models/train')
def training_status():
    return detector.training_status()


@app.post('/api/models/train')
def train():
    with lock:
        documents_to_train = training_documents()
        if not documents_to_train:
            raise HTTPException(409, 'Add and review at least one training image first')
        incomplete = [doc.filename for doc in documents_to_train if not doc.review_complete]
        if incomplete:
            examples = ', '.join(incomplete[:3])
            suffix = f' and {len(incomplete) - 3} more' if len(incomplete) > 3 else ''
            raise HTTPException(
                409,
                f'Mark every image review complete before training. Incomplete: {examples}{suffix}',
            )
        unnormalized = [doc.filename for doc in documents_to_train if doc.coordinate_space != 'canonical']
        if unnormalized:
            examples = ', '.join(unnormalized[:3])
            suffix = f' and {len(unnormalized) - 3} more' if len(unnormalized) > 3 else ''
            raise HTTPException(
                409,
                f'Generate physical perspective correction for every image before training. Missing: {examples}{suffix}',
            )
        if any(not point.reviewed for doc in documents_to_train for point in doc.annotations):
            raise HTTPException(409, 'Review every retained annotation before training')
        try:
            return detector.start_training(ROOT)
        except TrainingAlreadyRunning as exc:
            raise HTTPException(409, str(exc)) from exc
        except DetectorUnavailable as exc:
            raise HTTPException(503, str(exc)) from exc


@app.post('/api/images/{image_id}/predict')
def predict(image_id: str, payload: PredictionRequest):
    with lock:
        doc = read(image_id)
        if doc.coordinate_space != 'canonical' or not doc.perspective:
            raise HTTPException(409, 'Generate physical perspective correction before requesting predictions')
        if doc.model_version is not None:
            raise HTTPException(409, 'This image already has a prediction batch')
        image_path = storage_root(doc) / 'images' / f'{image_id}.png'
        perspective = dict(doc.perspective)
        perspective_file = perspective.get('file')

    try:
        result = detector.predict(image_path, perspective=perspective, model_id=payload.model_id)
    except UnknownModel as exc:
        raise HTTPException(404, str(exc)) from exc
    except DetectorUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    except PredictionFailed as exc:
        raise HTTPException(422, str(exc)) from exc

    # Prediction runs outside the document lock. Refuse to attach stale results if
    # the user corrected the image or another request imported a batch meanwhile.
    with lock:
        current = read(image_id)
        if current.review_only != doc.review_only:
            raise HTTPException(409, 'Image moved into training during prediction')
        if current.model_version is not None:
            raise HTTPException(409, 'This image already has a prediction batch')
        if (current.coordinate_space != 'canonical' or not current.perspective
                or current.perspective.get('file') != perspective_file):
            raise HTTPException(409, 'Image perspective changed during prediction; request predictions again')
        return candidates(image_id, result)


def finish_prediction(job, payload):
    try:
        predict(job['image_id'], payload)
        update = {'state': 'succeeded', 'message': 'Predictions ready for review'}
    except HTTPException as exc:
        update = {'state': 'failed', 'message': str(exc.detail), 'error_status': exc.status_code}
    except Exception:
        logging.getLogger(__name__).exception('Prediction failed for %s', job['image_id'])
        update = {'state': 'failed', 'message': 'Prediction failed unexpectedly. Check the API server log.',
                  'error_status': 500}
    with prediction_lock:
        job.update(update, finished_at=datetime.now(timezone.utc).isoformat())


@app.get('/api/images/{image_id}/prediction')
def prediction_status(image_id: str, request_id: uuid.UUID | None = None):
    read(image_id)
    with prediction_lock:
        job = prediction_jobs.get(image_id)
        if not job or (request_id is not None and job['request_id'] != str(request_id)):
            return {'state': 'idle', 'message': 'No prediction job is running.'}
        return dict(job)


@app.post('/api/images/{image_id}/prediction', status_code=202)
def start_prediction(image_id: str, payload: PredictionJobRequest):
    # Short, idempotent start requests can be retried if the connection drops.
    # Keep the latest job per image; inference never depends on an open HTTP socket.
    with prediction_lock, lock:
        doc = read(image_id)
        previous = prediction_jobs.get(image_id)
        if previous and previous['request_id'] == str(payload.request_id):
            if previous['model_id'] != payload.model_id:
                raise HTTPException(409, 'A prediction request ID cannot select a different model')
            return dict(previous)
        if previous and previous['state'] == 'running':
            raise HTTPException(409, 'A prediction is already running for this image')
        if doc.coordinate_space != 'canonical' or not doc.perspective:
            raise HTTPException(409, 'Generate physical perspective correction before requesting predictions')
        if doc.model_version is not None:
            raise HTTPException(409, 'This image already has a prediction batch')
        job = {
            'request_id': str(payload.request_id), 'image_id': image_id, 'model_id': payload.model_id,
            'state': 'running', 'message': 'Loading model and analyzing image. Large images may take several minutes.',
            'started_at': datetime.now(timezone.utc).isoformat(),
        }
        prediction_jobs[image_id] = job
        try:
            threading.Thread(target=finish_prediction, args=(job, payload),
                             name=f'varroa-prediction-{image_id}', daemon=True).start()
        except RuntimeError as exc:
            prediction_jobs.pop(image_id, None)
            raise HTTPException(503, 'Could not start prediction worker; try again') from exc
        return dict(job)


# Linked directories are deliberately local filesystem operations, like the existing data store.
from .exchange import (
    discard_review_images, export_bundle, import_predictions, place_donation_annotations, review_bundle_image,
    review_bundle_image_path, review_bundle_manifest, statistics,
)

class DirectoryRequest(BaseModel):
    directory: str


class ReviewImportRequest(DirectoryRequest):
    image_ids: list[str] | None = None
    discard_image_ids: list[str] = Field(default_factory=list)
    load_saved_annotations: bool = False


class ExchangeRequest(DirectoryRequest):
    dataset_version: str = Field(default="1", min_length=1)
    purpose: Literal["ground_truth", "unreviewed"] = "ground_truth"
    image_ids: list[str] | None = None

@app.post('/api/exchange/export')
def exchange_export(payload: ExchangeRequest):
    with lock:
        try:
            if payload.image_ids is not None:
                selected = [read(image_id) for image_id in payload.image_ids]
            else:
                selected = training_documents() if payload.purpose == 'ground_truth' else documents()
            return export_bundle(ROOT, selected, payload.directory, payload.dataset_version, payload.purpose, storage_root)
        except (ValueError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc

@app.post('/api/exchange/import')
def exchange_import(payload: DirectoryRequest):
    with lock:
        try:
            return import_predictions(payload.directory, read, write, validate_points, storage_root)
        except (ValueError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc


def donation_bundle(folder):
    try:
        directory, manifest = review_bundle_manifest(folder)
        validate_donation_source(directory, DONATION_ENVIRONMENT)
        return directory, manifest
    except (ValueError, OSError) as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post('/api/exchange/preview-review')
def exchange_preview_review(payload: DirectoryRequest):
    with lock:
        _, manifest = donation_bundle(payload.directory)
        return {
            "supports_saved_annotations": True,
            "images": [
                {"id": entry.id, "filename": entry.filename, "already_imported": donation_in_workspace(entry.id)}
                for entry in manifest.images
            ],
        }


def donation_in_workspace(image_id):
    try:
        canonical_id = str(uuid.UUID(image_id))
    except ValueError:
        return False
    return path(canonical_id).is_file()


@app.get('/api/exchange/review-thumbnail')
def exchange_review_thumbnail(directory: str, image_id: str):
    try:
        with lock:
            root, manifest = donation_bundle(directory)
            entry = next((entry for entry in manifest.images if entry.id == image_id), None)
            if entry is None:
                raise HTTPException(404, 'Unknown donation image')
            with Image.open(review_bundle_image_path(root, entry)) as source:
                if source.format not in ('JPEG', 'PNG'):
                    raise ValueError('Expected JPEG or PNG')
                source.draft('RGB', (360, 360))
                image = ImageOps.exif_transpose(source)
                image.thumbnail((360, 360))
                output = io.BytesIO()
                image.convert('RGB').save(output, 'JPEG', quality=82)
    except (ValueError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, 'Could not load donation thumbnail') from exc
    return Response(output.getvalue(), media_type='image/jpeg', headers={'Cache-Control': 'no-store'})


@app.post('/api/exchange/import-review')
def exchange_import_review(payload: ReviewImportRequest):
    imported, skipped, errors, discarded = [], 0, [], 0
    with lock:
        directory, manifest = donation_bundle(payload.directory)
        entries = {entry.id: entry for entry in manifest.images}
        selected_ids = set(entries) if payload.image_ids is None else set(payload.image_ids)
        discarded_ids = set(payload.discard_image_ids)
        if not (selected_ids | discarded_ids) <= entries.keys() or selected_ids & discarded_ids:
            raise HTTPException(422, 'Donation selection is stale or invalid. Preview the batch again.')
        if discarded_ids:
            workspace = ROOT.resolve()
            if directory.is_relative_to(workspace) or workspace.is_relative_to(directory):
                raise HTTPException(422, 'Delete unused requires a batch outside workspace data')
            if any(donation_in_workspace(image_id) for image_id in discarded_ids):
                raise HTTPException(409, 'An unused image is already in the workspace. Preview the batch again.')
        for entry in manifest.images:
            if entry.id not in selected_ids:
                continue
            try:
                image_id = str(uuid.UUID(entry.id))
                if path(image_id).is_file():
                    skipped += 1
                    continue
                source, info, corners, annotations, saved_canvas = review_bundle_image(
                    directory, entry, payload.load_saved_annotations)
                with source.open('rb') as stream:
                    store_image(stream, f'{image_id}.png', image_id, review_only=True,
                                expected_size=(info.width, info.height), corners=corners, sanitize=True,
                                saved_annotations=annotations, saved_canvas=saved_canvas)
                imported.append(image_id)
            except (HTTPException, ValueError, OSError) as exc:
                message = exc.detail if isinstance(exc, HTTPException) else str(exc)
                errors.append(f'{entry.filename}: {message}')
        if discarded_ids:
            if errors:
                errors.append('Unused images were kept because some selected images failed to import.')
            else:
                try:
                    discard_review_images(directory, manifest, discarded_ids)
                    discarded = len(discarded_ids)
                except (ValueError, OSError) as exc:
                    errors.append(f'Could not finish deleting unused images: {exc}')
    result = {'imported_image_ids': imported, 'skipped': skipped, 'errors': errors}
    if payload.image_ids is not None:
        result['discarded'] = discarded
    return result

@app.get('/api/images/{image_id}/review-statistics')
def review_statistics(image_id: str):
    with lock:
        doc = read(image_id)
        return statistics(storage_root(doc), doc)
