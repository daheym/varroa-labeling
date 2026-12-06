import io
import json
import copy
from uuid import uuid4
import pytest
from PIL import Image, PngImagePlugin
from fastapi.testclient import TestClient
from backend.app import main
from backend.app.interchange import load_bundle, dump, AnnotationFile, Manifest
from backend.app.exchange import bind_donation_workspace, original_annotations

@pytest.fixture
def client(tmp_path,monkeypatch):
    root=tmp_path/"store"
    for folder in ("images","annotations","corrected"):(root/folder).mkdir(parents=True)
    monkeypatch.setattr(main,"ROOT",root)
    return TestClient(main.app)

def upload(client):
    data=io.BytesIO();Image.new("RGB",(120,80),"white").save(data,format="PNG")
    doc=client.post("/api/images",files={"file":("photo.png",data.getvalue(),"image/png")}).json()
    return doc,data.getvalue()

def export(client,doc,output,purpose="unreviewed"):
    return client.post("/api/exchange/export",json={"directory":str(output),"dataset_version":"test-1",
        "purpose":purpose,"image_ids":[doc["image_id"]]})

def predictions(client,doc,tmp_path):
    root=tmp_path/"pool";assert export(client,doc,root).status_code==200
    manifest,docs=load_bundle(root)
    output=tmp_path/"predictions"
    payload=docs[0].model_dump(by_alias=True)
    payload["annotations"]=[{"id":f"pred_{i}","class":"varroa","x":10.125+i*20,"y":20.25,
        "bbox":{"x":8+i*20,"y":18,"width":6,"height":5},"source":"model","confidence":.87,
        "model_version":"varroa-v3","reviewed":False} for i in range(3)]
    dump(output/"annotations"/(doc["image_id"]+".json"),payload,AnnotationFile)
    m=manifest.model_dump();m["purpose"]="predictions"
    dump(output/"manifest.json",m,Manifest)
    response=client.post("/api/exchange/import",json={"directory":str(output)})
    assert response.status_code==200,response.text
    return response.json()[0],payload

def test_review_roundtrip_stats_and_original_bytes(client,tmp_path):
    doc,original=upload(client)
    assert export(client,doc,tmp_path/"unsafe","ground_truth").status_code==422
    doc,baseline=predictions(client,doc,tmp_path)
    assert export(client,doc,tmp_path/"unsafe2","ground_truth").status_code==422
    doc["annotations"][0]["reviewed"]=True
    doc["annotations"][1].update(x=31.5,reviewed=True,bbox=None)
    rejected=doc["annotations"].pop();rejected["reviewed"]=True
    doc["rejected_predictions"].append(rejected)
    doc["annotations"].append({"id":"human_added","className":"varroa","source":"human","x":80.5,"y":40.25,"reviewed":True})
    doc["review_complete"]=True
    response=client.put(f"/api/images/{doc['image_id']}/annotations",json=doc)
    assert response.status_code==200,response.text
    root=tmp_path/"ground-truth"
    assert export(client,doc,root,"ground_truth").status_code==200
    _,docs=load_bundle(root,training=True)
    assert (root/"images"/docs[0].image.filename).read_bytes()==original
    accepted,corrected,human=docs[0].annotations
    assert accepted.x==10.125 and corrected.x==31.5
    assert corrected.source=="model" and corrected.model_version=="varroa-v3" and corrected.confidence==.87
    assert human.source=="human" and human.reviewed
    stats=json.loads((root/"reviews"/(doc["image_id"]+".json")).read_text())
    assert [stats[k] for k in ("model_predictions","accepted_unchanged","corrected","rejected","manually_added","final_reviewed_mite_count")]==[3,1,1,1,1,3]
    assert json.loads((main.ROOT/"prediction_history"/(doc["image_id"]+".json")).read_text())["annotations"]==baseline["annotations"]


def test_canonical_roundtrip(client,tmp_path):
    doc,_=upload(client)
    doc=client.post(f"/api/images/{doc['image_id']}/perspective",json={"corners":[{"x":0,"y":0},{"x":119,"y":0},{"x":119,"y":79},{"x":0,"y":79}],"physical_width_mm":15,"physical_height_mm":10}).json()
    doc,baseline=predictions(client,doc,tmp_path)
    for a in doc["annotations"]:a["reviewed"]=True
    doc["review_complete"]=True
    response=client.put(f"/api/images/{doc['image_id']}/annotations",json=doc)
    assert response.status_code==200,response.text
    root=tmp_path/"reviewed";assert export(client,doc,root,"ground_truth").status_code==200
    _,docs=load_bundle(root,training=True)
    for actual,expected in zip(docs[0].annotations,baseline["annotations"]):
        assert actual.x==pytest.approx(expected["x"],abs=1e-9)
        assert actual.y==pytest.approx(expected["y"],abs=1e-9)
    stats=client.get(f"/api/images/{doc['image_id']}/review-statistics").json()
    assert stats["accepted_unchanged"]==3 and stats["corrected"]==0


def test_bad_import_and_immutable_provenance(client,tmp_path):
    doc,_=upload(client);doc,_=predictions(client,doc,tmp_path)
    doc["annotations"][0]["confidence"]=.99
    assert client.put(f"/api/images/{doc['image_id']}/annotations",json=doc).status_code==422
    assert client.post("/api/exchange/import",json={"directory":str(tmp_path/"predictions")}).status_code==422
    p=tmp_path/"predictions/manifest.json";m=json.loads(p.read_text());m["schema_version"]="2.0";p.write_text(json.dumps(m))
    r=client.post("/api/exchange/import",json={"directory":str(p.parent)})
    assert r.status_code==422 and "Unsupported schema_version" in r.text


def test_empty_image_requires_explicit_review(client,tmp_path):
    doc,_=upload(client)
    assert export(client,doc,tmp_path/"no","ground_truth").status_code==422
    doc["review_complete"]=True
    assert client.put(f"/api/images/{doc['image_id']}/annotations",json=doc).status_code==200
    assert export(client,doc,tmp_path/"yes","ground_truth").status_code==200
    assert load_bundle(tmp_path/"yes",training=True)[1][0].annotations==[]


@pytest.mark.parametrize("environment", [None, "production"])
def test_donation_bundle_imports_board_geometry_into_review_only(client, tmp_path, monkeypatch, environment):
    image_id = str(uuid4())
    filename = "identifying-test-name.png" if environment else "identifying-test-name.jpg"
    bundle = tmp_path / "training-export"
    (bundle / "images").mkdir(parents=True)
    image = bundle / "images" / filename
    exif = Image.Exif()
    exif[274] = 6
    exif[315] = "Synthetic Artist"
    exif[34853] = {1: "N", 2: (1.0, 2.0, 3.0)}
    if environment:
        info = PngImagePlugin.PngInfo()
        info.add_text("Comment", "Synthetic device information")
        Image.new("RGB", (80, 120), "white").save(image, exif=exif, pnginfo=info)
    else:
        Image.new("RGB", (80, 120), "white").save(image, exif=exif)
    manifest = {
        "schema_version": "1.0", "dataset_version": "training-export",
        "created_at": "2026-11-22T12:00:00Z", "purpose": "unreviewed",
        "reviewed_image_ids": [],
        "images": [{"id": image_id, "filename": filename, "annotation_file": f"{image_id}.json"}],
    }
    dump(bundle / "manifest.json", manifest, Manifest)
    sidecar = bundle / "annotations" / f"{image_id}.json"
    sidecar.parent.mkdir()
    sidecar.write_text(json.dumps({
        "schema_version": "1.0",
        "image": {"id": image_id, "filename": filename, "width": 120, "height": 80},
        "perspective": {"source_points": [[0, 0], [119, 0], [119, 79], [0, 79]],
                        "physical_width_mm": 30, "physical_height_mm": 20},
        # The downloader stores centers in canonical coordinates, which can
        # extend beyond the source raster's dimensions.
        "annotations": [{"id": "old-model-point", "x": 150, "y": 100, "reviewed": True}],
    }), encoding="utf-8")

    payload = {"directory": str(bundle)}
    if environment:
        monkeypatch.setattr(main, "DONATION_ENVIRONMENT", environment)
        assert client.post("/api/exchange/import-review", json=payload).status_code == 422
        marker = bundle / ".donation-source.json"
        marker.write_text(json.dumps({"source": "varroa-finder", "environment": "staging"}), encoding="utf-8")
        assert client.post("/api/exchange/import-review", json=payload).status_code == 422
        marker.write_text(json.dumps({"source": "varroa-finder", "environment": environment}), encoding="utf-8")
    response = client.post("/api/exchange/import-review", json=payload)
    assert response.status_code == 200, response.text
    assert response.json() == {"imported_image_ids": [image_id], "skipped": 0, "errors": []}
    base = f"/api/images/{image_id}"
    doc = client.get(base).json()
    assert doc["review_only"] and not doc["review_complete"]
    assert doc["coordinate_space"] == "canonical"
    assert doc["annotations"] == [] and doc["model_version"] is None
    assert doc["filename"] == f"{image_id}.png"
    with Image.open(io.BytesIO(client.get(base + "/original").content)) as original:
        assert original.format == "PNG" and original.size == (120, 80)
        assert not original.info and not original.getexif()
    assert client.get(base + "/corrected").status_code == 200
    assert not list((main.ROOT / "images").iterdir())
    assert not list((main.ROOT / "annotations").iterdir())
    assert client.post("/api/models/train").status_code == 409
    assert client.post("/api/exchange/import-review", json=payload).json() == {
        "imported_image_ids": [], "skipped": 1, "errors": [],
    }

    prediction_input = tmp_path / "prediction-input"
    assert export(client, doc, prediction_input).status_code == 200
    doc, _ = predictions(client, doc, tmp_path)
    assert doc["review_only"] and not doc["review_complete"]
    assert len(doc["annotations"]) == 3
    assert (main.ROOT / "review" / "prediction_history" / f"{image_id}.json").is_file()
    with pytest.raises(ValueError, match="explicitly reviewed ground_truth"):
        load_bundle(bundle, training=True)
    assert client.delete(base).status_code == 200
    assert client.get(base).status_code == 404
    assert not list((main.ROOT / "review" / "images").iterdir())

def test_donation_workspace_cannot_switch_environments(tmp_path):
    root = tmp_path / "store"
    bind_donation_workspace(root, "staging")
    bind_donation_workspace(root, "staging")
    for environment in (None, "production"):
        with pytest.raises(ValueError, match="different donation environment"):
            bind_donation_workspace(root, environment)


def test_saved_donation_annotations_open_unreviewed_at_local_scale(client, tmp_path):
    image_id = str(uuid4())
    bundle = tmp_path / "training-export"
    (bundle / "images").mkdir(parents=True)
    filename = f"{image_id}.png"
    sidecar = f"{image_id}.json"
    Image.new("RGB", (120, 80), "white").save(bundle / "images" / filename)
    dump(bundle / "manifest.json", {
        "schema_version": "1.0", "dataset_version": "saved-test", "created_at": "2026-11-22T12:00:00Z",
        "purpose": "unreviewed", "reviewed_image_ids": [],
        "images": [{"id": image_id, "filename": filename, "annotation_file": sidecar}],
    }, Manifest)
    (bundle / "annotations").mkdir()
    (bundle / "annotations" / sidecar).write_text(json.dumps({
        "schema_version": "1.0",
        "image": {"id": image_id, "filename": filename, "width": 120, "height": 80},
        "perspective": {"coordinate_space": "canonical", "output_width": 120, "output_height": 80,
                        "physical_width_mm": 30, "physical_height_mm": 20,
                        "source_points": [[0, 0], [119, 0], [119, 79], [0, 79]]},
        "annotations": [
            {"id": "predicted", "class": "varroa", "source": "model", "x": 90, "y": 20,
             "bbox": {"x": 85, "y": 15, "width": 10, "height": 10}, "confidence": .8,
             "model_version": "donor-model", "reviewed": True},
            {"id": "manual", "class": "varroa", "source": "human", "x": 30, "y": 40,
             "confidence": None, "model_version": None, "reviewed": True},
        ],
    }), encoding="utf-8")
    response = client.post("/api/exchange/import-review", json={
        "directory": str(bundle), "load_saved_annotations": True,
    })
    assert response.json() == {"imported_image_ids": [image_id], "skipped": 0, "errors": []}
    url = f"/api/images/{image_id}"
    doc = client.get(url).json()
    assert doc["review_only"] and not doc["review_complete"]
    assert doc["model_version"] == "donor-model"
    prediction, manual = doc["annotations"]
    assert prediction["confidence"] == .8 and prediction["bbox"]
    assert manual["source"] == "human"
    assert not prediction["reviewed"] and not manual["reviewed"]
    assert prediction["x"] == pytest.approx(doc["perspective"]["output_width"] * .75)
    assert prediction["y"] == pytest.approx(doc["perspective"]["output_height"] * .25)
    assert client.put(url + "/annotations", json=doc).status_code == 200
    manual["reviewed"] = True
    assert client.put(url + "/annotations", json=doc).json()["annotations"][1]["reviewed"]


def test_donation_preview_and_selective_cleanup(client, tmp_path):
    bundle = tmp_path / "training-export"
    for folder in ("images", "annotations", "reviews"):
        (bundle / folder).mkdir(parents=True)
    first, second, unused = [str(uuid4()) for _ in range(3)]
    entries = []
    for image_id in (first, second, unused):
        filename = f"{image_id}.jpg"
        sidecar = f"{image_id}.json"
        Image.new("RGB", (800, 400), "white").save(bundle / "images" / filename)
        dump(bundle / "annotations" / sidecar, {
            "schema_version": "1.0", "perspective": None, "annotations": [],
            "image": {"id": image_id, "filename": filename, "width": 800, "height": 400},
        }, AnnotationFile)
        (bundle / "reviews" / sidecar).write_text("{}", encoding="utf-8")
        entries.append({"id": image_id, "filename": filename, "annotation_file": sidecar})
    dump(bundle / "manifest.json", {
        "schema_version": "1.0", "dataset_version": "test", "created_at": "2026-11-22T12:00:00Z",
        "purpose": "unreviewed", "images": entries, "reviewed_image_ids": [unused],
    }, Manifest)
    provenance = bundle / "training-export.jsonl"
    provenance.write_text("".join(json.dumps({"trainingImageId": row["id"]}) + "\n" for row in entries),
                          encoding="utf-8")
    payload = {"directory": str(bundle)}
    preview_url = "/api/exchange/preview-review"
    import_url = "/api/exchange/import-review"
    preview = client.post(preview_url, json=payload).json()["images"]
    assert [row["id"] for row in preview] == [first, second, unused]
    assert not any(row["already_imported"] for row in preview)
    assert not client.get("/api/images").json()
    thumbnail = client.get("/api/exchange/review-thumbnail", params={**payload, "image_id": first})
    assert thumbnail.status_code == 200 and thumbnail.headers["Content-Type"] == "image/jpeg"
    with Image.open(io.BytesIO(thumbnail.content)) as image:
        assert image.size == (360, 180)

    result = client.post(import_url, json={**payload, "image_ids": [first]}).json()
    assert result == {"imported_image_ids": [first], "skipped": 0, "discarded": 0, "errors": []}
    assert len(load_bundle(bundle)[0].images) == 3
    assert client.post(preview_url, json=payload).json()["images"][0]["already_imported"]

    image_path = bundle / "images" / f"{second}.jpg"
    original = image_path.read_bytes()
    image_path.write_bytes(b"invalid image")
    selection = {**payload, "image_ids": [second], "discard_image_ids": [unused]}
    failed = client.post(import_url, json=selection).json()
    assert failed["discarded"] == 0 and failed["errors"]
    assert (bundle / "images" / f"{unused}.jpg").exists()

    image_path.write_bytes(original)
    result = client.post(import_url, json=selection).json()
    assert result == {"imported_image_ids": [second], "skipped": 0, "discarded": 1, "errors": []}
    remaining, _ = load_bundle(bundle)
    assert [entry.id for entry in remaining.images] == [first, second]
    assert remaining.reviewed_image_ids == []
    assert unused not in provenance.read_text("utf-8")
    assert not (bundle / "images" / f"{unused}.jpg").exists()
    assert not (bundle / "annotations" / f"{unused}.json").exists()
    assert not (bundle / "reviews" / f"{unused}.json").exists()
    assert client.post(import_url, json=selection).status_code == 422


def test_exif_original_bytes_and_coordinates(client,tmp_path):
    data=io.BytesIO()
    exif=Image.Exif();exif[274]=6
    Image.new("RGB",(120,80),"white").save(data,format="JPEG",exif=exif)
    doc=client.post("/api/images",files={"file":("rotated.jpg",data.getvalue(),"image/jpeg")}).json()
    assert (doc["original_width"],doc["original_height"])==(80,120)
    doc["annotations"]=[{"id":"rotated_point","x":70.125,"y":100.25,"source":"human","reviewed":True}]
    doc["review_complete"]=True
    assert client.put(f"/api/images/{doc['image_id']}/annotations",json=doc).status_code==200
    root=tmp_path/"oriented";assert export(client,doc,root,"ground_truth").status_code==200
    _,docs=load_bundle(root,training=True)
    assert (root/"images"/docs[0].image.filename).read_bytes()==data.getvalue()
    assert docs[0].annotations[0].x==70.125 and docs[0].annotations[0].y==100.25


def test_schema_examples():
    from pathlib import Path
    from backend.app.interchange import validate, ReviewFile
    root=Path(__file__).resolve().parents[2]/"examples/interchange"
    for name,kind in [("annotation",AnnotationFile),("prediction",AnnotationFile),("manifest",Manifest),("review",ReviewFile)]:
        validate(json.loads((root/(name+".json")).read_text()),kind)
