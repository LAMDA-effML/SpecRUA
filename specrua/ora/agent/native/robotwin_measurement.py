# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Private placement measurements bound to a single public RGB-D frame."""
import base64
import hashlib
import io
import time
import zlib

import numpy as np
from PIL import Image

from specrua.ora.agent.tools import grasp
from specrua.ora.agent.tools.robot import _append
from .placement_transfer import Frame


class PlacementFrame(Frame):
    def target_mask(self, runtime, read):
        if "placement_source" not in read:
            return super().target_mask(runtime, read)
        candidate = read["candidates"][0]
        identity = candidate["identity"]
        if (read["observation_id"] != self.observation_id or read["camera"] != identity["camera"]
                or read["placement_source"] != identity["source"] or read["text"] != identity["text"]
                or candidate["target_ref"] != "placement-" + grasp._canonical_hash(identity)[:24]):
            raise ValueError("placement_identity_mismatch")
        rgb, depth, calibration = self.paths
        grasp.validate_segmented_target_source(candidate, observation_id=self.observation_id,
                                               rgb_path=rgb, depth_path=depth, calibration_path=calibration)
        try:
            packed = zlib.decompress(base64.b64decode(candidate["mask_bits"], validate=True))
        except zlib.error as exc:
            raise ValueError("invalid_placement_mask") from exc
        if len(packed) != (self.depth.size + 7) // 8:
            raise ValueError("unaligned_placement_mask")
        mask = np.unpackbits(np.frombuffer(packed, np.uint8), count=self.depth.size).reshape(self.depth.shape)
        if hashlib.sha256(mask.tobytes()).hexdigest() != identity["mask_sha256"]:
            raise ValueError("placement_mask_mismatch")
        flags = [t.get("mask_touches_image_boundary") for t in read["perception_evidence"]["targets"]
                 if t["target_ref"] == candidate["target_ref"]]
        if len(flags) != 1 or flags[0] is not touches_edge(mask):
            raise ValueError("placement_boundary_mismatch")
        return mask.astype(bool)


def touches_edge(mask):
    return bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())


def _localize(source, text, raw, depth, provenance):
    identity = grasp._segmentation_source_identity(**source)
    binding = dict(observation_id=source["observation_id"], camera=source["camera"], text=text)
    candidates, targets = [], []
    for record in raw:
        mask = np.asarray(record["mask"], dtype=bool)
        if mask.shape != depth.shape:
            raise ValueError("unaligned_placement_mask")
        loc = grasp._mask_depth_localization(mask=mask, depth_m=depth, calibration_path=source["calibration_path"])
        target = dict(**binding, source=identity, **provenance, source_index=record["source_index"],
                      mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(), localization_method=grasp.LOCALIZATION_METHOD)
        ref = "placement-" + grasp._canonical_hash(target)[:24]
        bits = base64.b64encode(zlib.compress(np.packbits(mask).tobytes(), 1)).decode("ascii")
        candidates.append(dict(target_ref=ref, rank=record["rank"], bbox_xyxy=record["bbox_xyxy"], identity=target,
                               backend_score=record["backend_score"], localization=loc, mask_bits=bits))
        targets.append(dict(target_ref=ref, mask_touches_image_boundary=touches_edge(mask)))
    return dict(**binding, candidates=candidates, placement_source=identity,
                perception_evidence=dict(targets=targets, semantic_identity_verified=False))


def measurement(runtime, args):
    """Validate and localize the query before publishing any tool handles."""
    started = time.time()
    runtime._validate_public_arguments("vision_ground", args)
    _, request = runtime._grounding_request(args)
    source = {key: request[key] for key in ("observation_id", "camera", "rgb_path", "depth_path", "calibration_path")}
    backend = request["backend"]
    model = dict(id=backend.backend_id, version=backend.backend_version,
                 config_sha256=grasp._canonical_hash(dict(backend.configuration())))
    # Only reuse the exact, unannotated RGB PNG we decoded from this public camera.
    encoded = source["rgb_path"].read_bytes()
    with Image.open(io.BytesIO(encoded)) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        passthrough = image.format == "PNG" and image.mode == "RGB" and not image.info
    depth = np.load(source["depth_path"], allow_pickle=False).astype(np.float64)
    if depth.shape != rgb.shape[:2]:
        raise ValueError("unaligned_placement_rgbd")
    before = time.monotonic()
    query = dict(rgb_u8=rgb, text=request["text"], max_candidates=request["max_candidates"])
    if passthrough and type(backend) is grasp.Sam3ApiSegmenter:
        raw, diagnostics = backend._ground_text(**query, source_png=encoded)
    else:
        raw, diagnostics = backend.ground(**query)
    after = time.monotonic()
    result = _localize(source, request["text"], raw[:request["max_candidates"]], depth, dict(backend=model))
    _append(runtime.event_path, dict(type="robotwin_placement_measurement", arguments=args, result=result,
                                     diagnostics=diagnostics, started=started, finished=time.time(),
                                     backend_start_s=before, backend_end_s=after))
    return result


def transfer_receiver(runtime, before, after, body, destination):
    """Transfer only verified support pixels, never the old 3-D estimate or a public handle."""
    import cv2

    started = time.time()
    if (before.depth.shape != after.depth.shape or before.observation_id == after.observation_id
            or not np.allclose(before.intrinsic, after.intrinsic, atol=1e-6, rtol=0)
            or not np.allclose(before.camera_to_world, after.camera_to_world, atol=1e-6, rtol=0)):
        return None
    mask = before.target_mask(runtime, body)
    if mask.sum() < 64 or touches_edge(mask):
        return None
    halo = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2).astype(bool) & ~mask
    valid = ((np.abs(after.depth - before.depth) <= .003) & (after.depth > 0) & (before.depth > 0)
             & (np.max(np.abs(after.rgb - before.rgb), axis=2) <= 24))
    inside, border = float(valid[mask].mean()), float(valid[halo].mean())
    if inside < .99 or border < .98:
        return None
    rgb, depth, calibration = after.paths
    source = dict(observation_id=after.observation_id, camera=body["camera"], rgb_path=rgb,
                  depth_path=depth, calibration_path=calibration)
    c = body["candidates"][0]
    support = mask & valid
    y, x = np.nonzero(support)
    record = dict(rank=0, source_index=0, mask=support, backend_score=c["backend_score"],
                  bbox_xyxy=[int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)])
    origin = dict(observation_id=before.observation_id, target_ref=c["target_ref"], query=body["text"],
                  mask_agreement=inside, border_agreement=border)
    result = _localize(source, destination, [record], after.depth, dict(transfer=origin))
    loc = result["candidates"][0]["localization"]
    if (loc["status"] != "localized" or
            np.linalg.norm(np.subtract(loc["center_xyz_m"], c["localization"]["center_xyz_m"])) > .005):
        return None
    result["transfer"] = origin
    _append(runtime.event_path, dict(type="robotwin_receiver_relocalized", started=started, finished=time.time(),
                                     transfer=origin, result=result))
    return result


def public_receivers(frame, read, artifacts, overlay):
    """Stage one shared overview and its checked handles until the probe is collected."""
    from pathlib import Path
    from tempfile import TemporaryDirectory

    candidates = read["candidates"]
    data = io.BytesIO()
    overlay.save(data, format="PNG", compress_level=1)
    png = data.getvalue()
    digest = hashlib.sha256(png).hexdigest()
    camera = read["camera"]
    obs = grasp._safe_path_component(frame.observation_id, field_name="observation_id")
    view = grasp._safe_path_component(camera, field_name="camera")
    directory = Path("policy-observations") / obs / view / "segmentation-queries"
    name = f"receiver-{digest}.png"
    artifacts[directory / name] = png
    preview = dict(path=(directory / name).as_posix(), sha256=digest, bytes=len(png))
    if "placement_source" not in read:
        return candidates, preview
    identity = candidates[0]["identity"]
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        public, _ = grasp.materialize_target_masks(
            artifact_root=root, observation_id=obs, camera=camera, source=identity["source"], text=read["text"],
            backend_record=identity.get("backend") or {"transfer": identity["transfer"]},
            raw_candidates=[dict(c, source_index=c["identity"]["source_index"]) for c in candidates],
            max_candidates=2, rgb=frame.rgb, depth=frame.depth.astype(float), calibration_path=frame.paths[2],
            shared_overlay=dict(preview, path=name))
        artifacts.update({p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()})
    return public, preview
