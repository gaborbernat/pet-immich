"""Preserve confirmed assignments while applying a validated local identity model."""

import hashlib
import io
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from typing import TYPE_CHECKING, NotRequired, TypedDict, cast

import httpx
import joblib
from filelock import FileLock

from pet_immich.data import UNCERTAIN, UNKNOWN, Features, Sample, load_samples, private_write, save_samples
from pet_immich.detect import scan_missing
from pet_immich.extract import extract
from pet_immich.fusion import FusionModel
from pet_immich.network import local_request

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    import numpy as np
    from numpy.typing import NDArray

    from pet_immich.model import IdentityModel


def run(directory: Path, *, apply: bool, sync: bool) -> None:
    """Require approval and matching feature provenance before planning any writes."""
    with FileLock(directory / "run.lock", timeout=0):
        artifact = (directory / "approved.joblib").read_bytes()
        model = cast("IdentityModel | FusionModel", joblib.load(io.BytesIO(artifact)))
        if not model.approved:
            msg = "Model has not passed validation"
            raise ValueError(msg)
        identities = cast("dict[str, str]", json.loads((directory / "identities.json").read_text()))
        with httpx.Client(
            trust_env=False,
            event_hooks={"request": [local_request]},
            base_url=os.environ["IMMICH_URL"].rstrip("/"),
            headers={"x-api-key": os.environ["IMMICH_API_KEY"]},
            timeout=60,
        ) as client:
            if sync:
                with httpx.Client(
                    trust_env=False,
                    event_hooks={"request": [local_request]},
                    base_url=os.environ["IMMICH_URL"].rstrip("/"),
                    timeout=60,
                    headers={"x-api-key": os.environ.get("IMMICH_READ_API_KEY", os.environ["IMMICH_API_KEY"])},
                ) as reader:
                    discover(directory, reader, os.environ["PET_TAGGER_URL"])
                    if (weights := directory / "models" / "detector.pt").exists():
                        scan_missing(directory, reader, os.environ["PET_TAGGER_URL"], weights)
                extract(load_samples(directory / "samples.json"), directory, os.environ["PET_TAGGER_URL"])
            samples = load_samples(directory / "samples.json")
            features = Features.load(directory / "features.npz")
            if model.signature != features.signature:
                msg = "Feature extractor differs from the validated model"
                raise ValueError(msg)
            rows = {key: index for index, key in enumerate(features.ids)}
            predictions = _predict(model, samples, features, directory, sync=sync)
            planned = []
            for sample in samples:
                if sample.id not in rows or sample.label in {UNCERTAIN, UNKNOWN}:
                    continue
                index = rows[sample.id]
                name = str(predictions[index])
                if not name or not features.valid[index] or sample.label not in {None, name}:
                    continue
                if name not in identities:
                    msg = "Missing identity mapping for a predicted class"
                    raise ValueError(msg)
                faces = fetch_faces(client, sample.asset_id)
                planned.append(Assignment(sample, identities[name], face_action(sample, identities[name], faces)))
            private_write(directory / "plan.json", json.dumps([asdict(item) for item in planned]).encode())
            sys.stdout.write(json.dumps(dict(Counter(item.action for item in planned))) + "\n")
            if apply:
                apply_assignments(client, planned, directory, hashlib.sha256(artifact).hexdigest())


def _predict(
    model: IdentityModel | FusionModel, samples: list[Sample], features: Features, directory: Path, *, sync: bool
) -> NDArray[np.str_]:
    if isinstance(model, FusionModel):
        if sync:
            extract(samples, directory / "large", os.environ["PET_TAGGER_URL"])
        return model.predict(samples, features, Features.load(directory / "large" / "features.npz"))
    return model.predict(features.matrix(model.mode))


def discover(directory: Path, client: httpx.Client, tagger_url: str) -> None:
    """Scan by asset ID so late uploads of old photographs are not missed."""
    seen_path = directory / "scanned.json"
    seen = set(json.loads(seen_path.read_text())) if seen_path.exists() else set()
    samples = load_samples(directory / "samples.json")
    seen.update(sample.asset_id for sample in samples)
    pending = [asset for asset in _images(client) if asset["id"] not in seen]
    sys.stdout.write(f"Discovery: {len(pending)} new assets\n")
    sys.stdout.flush()
    # The tagger loads its models when a request opens and unloads them once none is left. A load takes minutes on a
    # small CPU, so two overlapping requests keep the models loaded for the batch and the timeout covers one load.
    with (
        httpx.Client(
            trust_env=False, event_hooks={"request": [local_request]}, base_url=tagger_url, timeout=900
        ) as tagger,
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        try:
            for asset, crops in zip(pending, pool.map(partial(_crops, tagger), pending), strict=True):
                samples.extend(
                    Sample(f"{asset['id']}:{index}", asset["id"], box, asset["fileCreatedAt"])
                    for index, box in enumerate(crops)
                )
                seen.add(asset["id"])
        finally:
            save_samples(directory / "samples.json", samples)
            private_write(seen_path, json.dumps(sorted(seen)).encode())
            sys.stdout.write(f"Discovery: {len(seen)} scanned assets, {len(samples)} cached crops\n")
            sys.stdout.flush()


def _images(client: httpx.Client) -> Iterator[dict[str, str]]:
    page = 1
    while True:
        response = client.post("/api/search/metadata", json={"type": "IMAGE", "size": 1000, "page": page})
        response.raise_for_status()
        assets = response.json()["assets"]
        yield from cast("list[dict[str, str]]", assets["items"])
        if not assets.get("nextPage"):
            return
        page = int(assets["nextPage"])


def _crops(tagger: httpx.Client, asset: dict[str, str]) -> list[tuple[float, float, float, float]]:
    response = tagger.get(f"/api/asset/{asset['id']}/crops")
    response.raise_for_status()
    crops = cast("list[dict[str, list[float]]]", response.json()["crops"])
    return [(left, top, right, bottom) for left, top, right, bottom in (crop["bbox"] for crop in crops)]


def fetch_faces(client: httpx.Client, asset_id: str) -> list[Face]:
    response = client.get("/api/faces", params={"id": asset_id})
    response.raise_for_status()
    return cast("list[Face]", response.json())


def face_action(sample: Sample, person: str, faces: list[Face]) -> str:
    """Protect existing faces before adding another identity to the same crop."""
    for face in faces:
        horizontal = (face["boundingBoxX1"] + face["boundingBoxX2"]) / (2 * face["imageWidth"])
        vertical = (face["boundingBoxY1"] + face["boundingBoxY2"]) / (2 * face["imageHeight"])
        if sample.box[0] <= horizontal <= sample.box[2] and sample.box[1] <= vertical <= sample.box[3]:
            if (face.get("person") or {}).get("id") == person:
                return "exists"
            return "conflict"
    return "create"


def apply_assignments(client: httpx.Client, planned: list[Assignment], directory: Path, version: str) -> None:
    """Verify server state after each write so retries do not duplicate faces."""
    audit_path = directory / "applied.json"
    audit = json.loads(audit_path.read_text()) if audit_path.exists() else []
    for assignment in planned:
        sample = assignment.sample
        if (
            assignment.action != "create"
            or face_action(sample, assignment.person, fetch_faces(client, sample.asset_id)) != "create"
        ):
            continue
        left, top, right, bottom = sample.box
        response = client.post(
            "/api/faces",
            json={
                "assetId": sample.asset_id,
                "personId": assignment.person,
                "imageWidth": 10000,
                "imageHeight": 10000,
                "x": int(left * 10000),
                "y": int(top * 10000),
                "width": max(1, int((right - left) * 10000)),
                "height": max(1, int((bottom - top) * 10000)),
            },
        )
        response.raise_for_status()
        faces = fetch_faces(client, sample.asset_id)
        if face_action(sample, assignment.person, faces) != "exists":
            msg = "Immich did not retain the requested face assignment"
            raise RuntimeError(msg)
        audit.append({
            "sample": asdict(sample),
            "person": assignment.person,
            "model": version,
            "face_ids": [face["id"] for face in faces if face_action(sample, assignment.person, [face]) == "exists"],
            "verified": True,
        })
        private_write(audit_path, json.dumps(audit).encode())


@dataclass(frozen=True)
class Assignment:
    """Keep the intended person with the crop for read-back verification."""

    sample: Sample
    person: str
    action: str


class Face(TypedDict):
    """Represent Immich's pixel-space boxes without assuming a person is assigned."""

    id: NotRequired[str]
    imageWidth: int
    imageHeight: int
    boundingBoxX1: int
    boundingBoxX2: int
    boundingBoxY1: int
    boundingBoxY2: int
    person: dict[str, str] | None


__all__ = ["Assignment", "Face", "apply_assignments", "discover", "face_action", "run"]
