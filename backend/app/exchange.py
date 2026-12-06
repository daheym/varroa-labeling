"""File-only exchange adapter for the local annotation application."""
import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp
from PIL import Image, ImageOps
from .interchange import AnnotationFile, ImageInfo, Manifest, ReviewFile, validate, dump, load_bundle
from .models import Annotation, Corners
from .perspective import transform_points

donation_environments = {"local", "staging", "production"}

def bind_donation_workspace(root, environment):
    marker = root / ".donation-environment"
    if environment is not None:
        if environment not in donation_environments:
            raise ValueError("Invalid VARROA_DONATION_ENVIRONMENT")
        root.mkdir(parents=True, exist_ok=True)
        try:
            with marker.open("x", encoding="utf-8") as file:
                file.write(environment + "\n")
        except FileExistsError:
            pass
    if marker.exists() and marker.read_text("utf-8").strip() != environment:
        raise ValueError("The review workspace belongs to a different donation environment")

def validate_donation_source(directory, environment):
    if directory.name.startswith(".partial-"):
        raise ValueError("Choose a published donation bundle")
    marker = directory / ".donation-source.json"
    if not marker.is_file():
        if environment is not None:
            raise ValueError("This review workspace requires an environment-scoped donation bundle")
        return
    source = json.loads(marker.read_text("utf-8"))
    if (not isinstance(source, dict) or source.get("source") not in ("varroa-finder", "imker-app")
            or source.get("environment") not in ("local", "staging", "production")
            or source["environment"] != environment):
        raise ValueError("Donation bundle environment does not match the review workspace")

def original_annotations(doc):
    result = []
    for a in doc.annotations:
        x,y = a.x,a.y
        if doc.coordinate_space == "canonical":
            x,y = transform_points([(x,y)], doc.perspective["inverse_homography"])[0]
        result.append({"id": a.id, "class": "varroa", "x": x, "y": y,
            "bbox": a.bbox, "source": a.source, "confidence": a.confidence,
            "model_version": a.model_version or (doc.model_version if a.source == "model" else None), "reviewed": a.reviewed})
    return result

def annotation_document(doc, filename):
    return {"schema_version": "1.0", "image": {"id": doc.image_id, "filename": filename,
        "width": doc.original_width, "height": doc.original_height},
        "perspective": doc.perspective, "annotations": original_annotations(doc)}

def statistics(root, doc):
    baseline = root / "prediction_history" / (doc.image_id + ".json")
    predictions = json.loads(baseline.read_text("utf-8"))["annotations"] if baseline.exists() else []
    before = root / "prediction_history" / (doc.image_id + ".before.json")
    existing_humans = {a["id"] for a in json.loads(before.read_text("utf-8"))["annotations"] if a["source"] == "human"} if before.exists() else set()
    current = {a["id"]: a for a in original_annotations(doc)}
    accepted = corrected = rejected = 0
    for a in predictions:
        b = current.get(a["id"])
        if b is None:
            rejected += 1
        elif b["reviewed"]:
            if abs(a["x"]-b["x"]) < 1e-7 and abs(a["y"]-b["y"]) < 1e-7 and a.get("bbox") == b.get("bbox"):
                accepted += 1
            else:
                corrected += 1
    return {"schema_version":"1.0", "image_id":doc.image_id, "model_predictions":len(predictions),
        "accepted_unchanged":accepted, "corrected":corrected, "rejected":rejected,
        "manually_added":sum(a.source == "human" and a.reviewed and a.id not in existing_humans for a in doc.annotations),
        "final_reviewed_mite_count":sum(a.reviewed for a in doc.annotations)}

def review_bundle_manifest(directory):
    root = Path(directory).resolve()
    payload = json.loads((root / "manifest.json").read_text("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Expected a donation manifest object")
    manifest = validate(payload, Manifest)
    if manifest.purpose != "unreviewed":
        raise ValueError("Expected an unreviewed image bundle")
    return root, manifest


def review_bundle_image_path(root, entry):
    source = (root / "images" / entry.filename).resolve()
    if not source.is_relative_to(root):
        raise ValueError("Bundle path escapes the review folder")
    return source


def review_bundle_image(root, entry):
    source = review_bundle_image_path(root, entry)
    sidecar = (root / "annotations" / entry.annotation_file).resolve()
    if not sidecar.is_relative_to(root):
        raise ValueError("Bundle path escapes the review folder")
    payload = json.loads(sidecar.read_text("utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != "1.0":
        raise ValueError("Expected a version 1 annotation file")
    info = ImageInfo.model_validate(payload.get("image"))
    if (info.id, info.filename) != (entry.id, entry.filename):
        raise ValueError("Manifest and annotation image identity differ")
    # Donations store the previous model's boxes in canonical pixels. Keep those
    # in the source bundle and use only the board geometry for a fresh review.
    metadata = payload.get("perspective")
    corners = None
    if metadata is not None:
        if not isinstance(metadata, dict):
            raise ValueError("Invalid perspective metadata")
        points = metadata.get("source_points", metadata.get("source_corners"))
        if not isinstance(points, list) or any(not isinstance(point, list) or len(point) != 2 for point in points):
            raise ValueError("Expected four source board corners")
        corners = Corners(corners=[dict(x=x, y=y) for x, y in points],
                          physical_width_mm=metadata.get("physical_width_mm"),
                          physical_height_mm=metadata.get("physical_height_mm"))
    return source, info, corners


def discard_review_images(root, manifest, discarded_ids):
    """Prune the local bundle, keeping its remaining files and indexes usable."""
    manifest_path = root / "manifest.json"
    provenance = root / "training-export.jsonl"
    paths = []
    for entry in manifest.images:
        if entry.id in discarded_ids:
            paths.extend((root / "images" / entry.filename,
                          root / "annotations" / entry.annotation_file,
                          root / "reviews" / (entry.id + ".json")))
    for file in [manifest_path, provenance, *paths]:
        if file.resolve() != file or (file.exists() and not file.is_file()):
            raise ValueError("Delete unused requires regular files inside the donation batch")

    updated = manifest.model_dump()
    updated["images"] = [entry for entry in updated["images"] if entry["id"] not in discarded_ids]
    updated["reviewed_image_ids"] = [
        image_id for image_id in manifest.reviewed_image_ids if image_id not in discarded_ids
    ]
    retained_lines = None
    if provenance.is_file():
        retained_lines = []
        for line in provenance.read_text("utf-8").splitlines(keepends=True):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict) or not isinstance(record.get("trainingImageId"), str):
                raise ValueError("Invalid training-export provenance")
            if record["trainingImageId"] not in discarded_ids:
                retained_lines.append(line)

    # Stage on the same volume so file moves and replacement of the indexes are atomic.
    staging = Path(mkdtemp(prefix=".discard-", dir=root))
    moved = []
    provenance_replaced = False
    try:
        dump(staging / "manifest.json", updated, Manifest)
        if retained_lines is not None:
            (staging / "provenance.jsonl").write_text("".join(retained_lines), encoding="utf-8")
            shutil.copyfile(provenance, staging / "original-provenance.jsonl")
        for file in paths:
            if file.is_file():
                temporary = staging / str(len(moved))
                file.replace(temporary)
                moved.append((file, temporary))
        if retained_lines is not None:
            (staging / "provenance.jsonl").replace(provenance)
            provenance_replaced = True
        (staging / "manifest.json").replace(manifest_path)
    except (ValueError, OSError):
        for original, temporary in reversed(moved):
            temporary.replace(original)
        if provenance_replaced:
            (staging / "original-provenance.jsonl").replace(provenance)
        shutil.rmtree(staging)
        raise
    shutil.rmtree(staging)


def export_bundle(root, documents, output, dataset_version, purpose, storage_root):
    output = Path(output).resolve()
    root = Path(root).resolve()
    if output.exists() or output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError("Choose a new export directory outside application data")
    if not documents:
        raise ValueError("No images selected")
    prepared = []
    annotation_ids = set()
    for doc in documents:
        if purpose == "ground_truth" and doc.review_only:
            raise ValueError("Add review-only images to training before ground-truth export")
        if purpose == "ground_truth" and (not doc.review_complete or any(not a.reviewed for a in doc.annotations)):
            raise ValueError("Finish image review before ground-truth export (including empty images)")
        source = storage_root(doc) / "images" / (doc.image_id + ".original")
        with Image.open(source) as im:
            if im.format not in ("JPEG", "PNG"):
                raise ValueError("Only original JPEG/PNG images are supported")
            if ImageOps.exif_transpose(im).size != (doc.original_width, doc.original_height):
                raise ValueError("Original image dimensions differ from document")
            suffix = ".jpg" if im.format == "JPEG" else ".png"
        filename = doc.image_id + suffix
        payload = annotation_document(doc, filename)
        validate(payload, AnnotationFile)
        for a in doc.annotations:
            if a.id in annotation_ids:
                raise ValueError("duplicate annotation IDs across images")
            annotation_ids.add(a.id)
        prepared.append((doc,source,filename,payload))
    manifest = {"schema_version":"1.0", "dataset_version":dataset_version,
        "created_at":datetime.now(timezone.utc).isoformat(), "purpose":purpose,
        "reviewed_image_ids":[d.image_id for d in documents if d.review_complete],
        "images":[{"id":d.image_id,"filename":f,"annotation_file":d.image_id+".json"} for d,_,f,_ in prepared]}
    validate(manifest, Manifest)
    output.mkdir(parents=True)
    (output/"images").mkdir()
    for doc,source,filename,payload in prepared:
        shutil.copyfile(source, output/"images"/filename)
        dump(output/"annotations"/(doc.image_id+".json"), payload, AnnotationFile)
        if doc.review_complete:
            dump(output/"reviews"/(doc.image_id+".json"), statistics(storage_root(doc),doc), ReviewFile)
    dump(output/"manifest.json", manifest, Manifest)
    load_bundle(output, training=purpose == "ground_truth")
    return manifest

def import_predictions(directory, read, write, validate_points, storage_root):
    manifest, docs = load_bundle(directory, images=False)
    if manifest.purpose != "predictions":
        raise ValueError("Expected a predictions manifest")
    prepared = []
    for incoming in docs:
        doc = read(incoming.image.id)
        if (doc.original_width,doc.original_height) != (incoming.image.width,incoming.image.height):
            raise ValueError("Prediction dimensions differ from original image")
        with Image.open(storage_root(doc)/"images"/(doc.image_id+".original")) as im:
            expected = doc.image_id + (".jpg" if im.format == "JPEG" else ".png")
        if incoming.image.filename != expected:
            raise ValueError("Prediction filename differs from exported image")
        if doc.model_version is not None:
            raise ValueError("Image already has a prediction batch; preserve its review before resetting annotations")
        before = doc.model_dump_json(indent=2)
        for a in incoming.annotations:
            x,y = a.x,a.y
            if doc.coordinate_space == "canonical":
                x,y = transform_points([(x,y)],doc.perspective["homography"])[0]
            doc.annotations.append(Annotation(id=a.id,x=x,y=y,source="model",confidence=a.confidence,
                model_version=a.model_version, bbox=a.bbox.model_dump() if a.bbox else None,reviewed=False))
        doc.review_complete = False
        doc.model_version = next((a.model_version for a in incoming.annotations), "empty-prediction-batch")
        validate_points(doc)
        prepared.append((doc,incoming,before))
    # Validate every member before mutating any document.
    for doc,incoming,before in prepared:
        root = storage_root(doc)
        dump(root/"prediction_history"/(doc.image_id+".json"),incoming.model_dump(by_alias=True),AnnotationFile)
        (root/"prediction_history"/(doc.image_id+".before.json")).write_text(before,encoding="utf-8")
        write(doc)
    return [doc for doc,_,_ in prepared]
