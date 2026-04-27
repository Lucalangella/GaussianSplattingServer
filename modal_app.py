"""
Gaussian Capture — Modal serverless GPU backend.

Deploy:  modal deploy modal_app.py
Dev:     modal serve modal_app.py
"""

from __future__ import annotations

import io
import json
import logging
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import modal

# ---------------------------------------------------------------------------
# Modal setup
# ---------------------------------------------------------------------------

app = modal.App("gaussian-capture")

volume = modal.Volume.from_name("gaussian-capture-data", create_if_missing=True)

DATA_DIR = Path("/data")

image = (
    modal.Image.from_registry("ubuntu:22.04", add_python="3.11")
    .apt_install("colmap", "libgl1-mesa-glx", "libglib2.0-0")
    .pip_install(
        "fastapi==0.115.6",
        "python-multipart==0.0.20",
        "torch>=2.1.0",
        "gsplat>=1.0.0",
        "numpy>=1.24.0",
        "Pillow>=10.0.0",
        "opencv-python-headless>=4.8.0",
        "plyfile>=1.1",
    )
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("gaussian-capture")

MAX_TRAINING_ITERATIONS = 7_000

# ---------------------------------------------------------------------------
# Storage helpers (all paths under /data on the Volume)
# ---------------------------------------------------------------------------


def _project_dir(pid: str) -> Path:
    d = DATA_DIR / pid
    d.mkdir(parents=True, exist_ok=True)
    return d


def _frames_dir(pid: str) -> Path:
    d = _project_dir(pid) / "frames"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _colmap_dir(pid: str) -> Path:
    d = _project_dir(pid) / "colmap"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _model_dir(pid: str) -> Path:
    d = _project_dir(pid) / "model"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _status_path(pid: str) -> Path:
    return _project_dir(pid) / "status.json"


def _save_status(status: dict) -> None:
    path = _status_path(str(status["id"]))
    path.write_text(json.dumps(status, default=str))


def _load_status(pid: str) -> dict | None:
    path = _status_path(pid)
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _list_projects() -> list[dict]:
    if not DATA_DIR.exists():
        return []
    projects = []
    for child in DATA_DIR.iterdir():
        if not child.is_dir():
            continue
        sp = child / "status.json"
        if sp.exists():
            try:
                projects.append(json.loads(sp.read_text()))
            except Exception:
                continue
    return sorted(projects, key=lambda p: p.get("created_at", ""), reverse=True)


def _frame_count(pid: str) -> int:
    d = _frames_dir(pid)
    return len(list(d.glob("*.jpg"))) + len(list(d.glob("*.png")))


# ---------------------------------------------------------------------------
# COLMAP runner
# ---------------------------------------------------------------------------


def _run_cmd(args: list[str]) -> None:
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed: {result.stderr[:500]}")


def run_colmap(pid: str) -> Path:
    images = _frames_dir(pid)
    workspace = _colmap_dir(pid)
    db_path = workspace / "database.db"
    sparse_dir = workspace / "sparse"
    sparse_dir.mkdir(parents=True, exist_ok=True)

    _run_cmd([
        "colmap", "feature_extractor",
        "--database_path", str(db_path),
        "--image_path", str(images),
        "--ImageReader.single_camera", "1",
        "--ImageReader.camera_model", "SIMPLE_PINHOLE",
        "--SiftExtraction.use_gpu", "1",
    ])

    _run_cmd([
        "colmap", "exhaustive_matcher",
        "--database_path", str(db_path),
        "--SiftMatching.use_gpu", "1",
    ])

    _run_cmd([
        "colmap", "mapper",
        "--database_path", str(db_path),
        "--image_path", str(images),
        "--output_path", str(sparse_dir),
    ])

    reconstruction = sparse_dir / "0"
    if not reconstruction.exists():
        raise RuntimeError("COLMAP produced no reconstruction")

    text_dir = workspace / "sparse_text"
    text_dir.mkdir(parents=True, exist_ok=True)
    _run_cmd([
        "colmap", "model_converter",
        "--input_path", str(reconstruction),
        "--output_path", str(text_dir),
        "--output_type", "TXT",
    ])

    return text_dir


# ---------------------------------------------------------------------------
# COLMAP text parsers
# ---------------------------------------------------------------------------


def _parse_cameras_txt(path: Path) -> dict[int, dict]:
    cameras = {}
    for line in path.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        cam_id = int(parts[0])
        model = parts[1]
        w, h = int(parts[2]), int(parts[3])
        params = [float(p) for p in parts[4:]]
        cameras[cam_id] = {"model": model, "w": w, "h": h, "params": params}
    return cameras


def _parse_images_txt(path: Path) -> list[dict]:
    images = []
    lines = [l for l in path.read_text().splitlines() if not l.startswith("#") and l.strip()]
    for i in range(0, len(lines), 2):
        parts = lines[i].split()
        images.append({
            "qvec": [float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])],
            "tvec": [float(parts[5]), float(parts[6]), float(parts[7])],
            "camera_id": int(parts[8]),
            "name": parts[9],
        })
    return images


def _parse_points3d_txt(path: Path):
    import numpy as np
    pts, colors = [], []
    for line in path.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        pts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        colors.append([int(parts[4]), int(parts[5]), int(parts[6])])
    return np.array(pts, dtype=np.float32), np.array(colors, dtype=np.float32) / 255.0


def _qvec_to_rotmat(qvec):
    import numpy as np
    w, x, y, z = qvec
    return np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z,     2*x*z + 2*w*y],
        [2*x*y + 2*w*z,     1 - 2*x*x - 2*z*z,  2*y*z - 2*w*x],
        [2*x*z - 2*w*y,     2*y*z + 2*w*x,       1 - 2*x*x - 2*y*y],
    ], dtype=np.float32)


# ---------------------------------------------------------------------------
# 3DGS trainer
# ---------------------------------------------------------------------------


def train_gaussians(sparse_dir: Path, images_dir: Path, output_dir: Path) -> dict:
    import cv2
    import numpy as np
    import torch
    from gsplat import rasterization
    from plyfile import PlyData, PlyElement

    device = torch.device("cuda")

    cams = _parse_cameras_txt(sparse_dir / "cameras.txt")
    imgs = _parse_images_txt(sparse_dir / "images.txt")
    pts3d, colors3d = _parse_points3d_txt(sparse_dir / "points3D.txt")

    init_points = torch.tensor(pts3d, device=device)
    init_colors = torch.tensor(colors3d, device=device)

    viewmats, Ks, gt_images = [], [], []
    for img_info in imgs:
        cam = cams[img_info["camera_id"]]
        R = _qvec_to_rotmat(img_info["qvec"])
        t = np.array(img_info["tvec"], dtype=np.float32)

        W2C = np.eye(4, dtype=np.float32)
        W2C[:3, :3] = R
        W2C[:3, 3] = t

        if cam["model"] == "SIMPLE_PINHOLE":
            f, cx, cy = cam["params"][0], cam["params"][1], cam["params"][2]
            fx = fy = f
        elif cam["model"] == "PINHOLE":
            fx, fy, cx, cy = cam["params"][:4]
        else:
            fx = fy = cam["params"][0]
            cx, cy = cam["w"] / 2, cam["h"] / 2

        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)

        img_path = images_dir / img_info["name"]
        if not img_path.exists():
            continue
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h_t, w_t = cam["h"], cam["w"]
        if rgb.shape[:2] != (h_t, w_t):
            rgb = cv2.resize(rgb, (w_t, h_t))

        viewmats.append(torch.tensor(W2C, device=device))
        Ks.append(torch.tensor(K, device=device))
        gt_images.append(torch.tensor(rgb, device=device, dtype=torch.float32) / 255.0)

    if not gt_images:
        raise RuntimeError("No valid training images found")

    height, width = gt_images[0].shape[0], gt_images[0].shape[1]
    n_views = len(gt_images)

    n = len(init_points)
    means = init_points.clone().requires_grad_(True)
    scales = torch.full((n, 3), -5.0, device=device).requires_grad_(True)
    quats = torch.zeros((n, 4), device=device)
    quats[:, 0] = 1.0
    quats = quats.requires_grad_(True)
    opacities_logit = torch.full((n,), 0.0, device=device).requires_grad_(True)
    sh0 = (init_colors - 0.5).unsqueeze(1).clone().requires_grad_(True)

    optimizer = torch.optim.Adam([
        {"params": [means], "lr": 1.6e-4},
        {"params": [scales], "lr": 5e-3},
        {"params": [quats], "lr": 1e-3},
        {"params": [opacities_logit], "lr": 5e-2},
        {"params": [sh0], "lr": 2.5e-3},
    ])

    for step in range(MAX_TRAINING_ITERATIONS):
        idx = torch.randint(0, n_views, (1,)).item()
        gt = gt_images[idx]

        rendered, _, _ = rasterization(
            means=means,
            quats=quats / (quats.norm(dim=-1, keepdim=True) + 1e-8),
            scales=torch.exp(scales),
            opacities=torch.sigmoid(opacities_logit),
            colors=sh0.squeeze(1) + 0.5,
            viewmats=viewmats[idx].unsqueeze(0),
            Ks=Ks[idx].unsqueeze(0),
            width=width,
            height=height,
            packed=False,
        )

        loss = torch.nn.functional.l1_loss(rendered.squeeze(0), gt)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % 500 == 0:
            logger.info("Step %d/%d — loss %.4f", step, MAX_TRAINING_ITERATIONS, loss.item())

    state = {
        "means": means.detach(),
        "scales": scales.detach(),
        "quats": quats.detach(),
        "opacities_logit": opacities_logit.detach(),
        "sh0": sh0.detach(),
    }
    torch.save(state, output_dir / "model.pt")

    with torch.no_grad():
        means_np = means.cpu().numpy()
        scales_np = torch.exp(scales).cpu().numpy()
        quats_np = (quats / (quats.norm(dim=-1, keepdim=True) + 1e-8)).cpu().numpy()
        opac_np = torch.sigmoid(opacities_logit).cpu().numpy()
        colors_np = (sh0.squeeze(1) + 0.5).clamp(0, 1).cpu().numpy()

    n_pts = len(means_np)
    dtype = [
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
        ("f_dc_0", "f4"), ("f_dc_1", "f4"), ("f_dc_2", "f4"),
        ("opacity", "f4"),
        ("scale_0", "f4"), ("scale_1", "f4"), ("scale_2", "f4"),
        ("rot_0", "f4"), ("rot_1", "f4"), ("rot_2", "f4"), ("rot_3", "f4"),
    ]
    arr = np.zeros(n_pts, dtype=dtype)
    arr["x"], arr["y"], arr["z"] = means_np[:, 0], means_np[:, 1], means_np[:, 2]
    arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"] = colors_np[:, 0], colors_np[:, 1], colors_np[:, 2]
    arr["opacity"] = opac_np
    arr["scale_0"], arr["scale_1"], arr["scale_2"] = scales_np[:, 0], scales_np[:, 1], scales_np[:, 2]
    arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"] = (
        quats_np[:, 0], quats_np[:, 1], quats_np[:, 2], quats_np[:, 3],
    )
    el = PlyElement.describe(arr, "vertex")
    PlyData([el]).write(str(output_dir / "scene.ply"))

    return {
        "point_count": n_pts,
        "bbox_min": means.min(dim=0).values.tolist(),
        "bbox_max": means.max(dim=0).values.tolist(),
    }


# ---------------------------------------------------------------------------
# Server-side renderer
# ---------------------------------------------------------------------------

_renderer_cache: dict[str, dict] = {}


def _get_renderer_state(pid: str):
    import torch

    if pid not in _renderer_cache:
        model_path = _model_dir(pid) / "model.pt"
        if not model_path.exists():
            raise FileNotFoundError(f"No trained model for project {pid}")
        _renderer_cache[pid] = torch.load(model_path, map_location="cuda", weights_only=True)
    return _renderer_cache[pid]


def render_frame(pid: str, view_matrix: list[float], fov_y: float, width: int, height: int) -> bytes:
    import numpy as np
    import torch
    from gsplat import rasterization
    from PIL import Image

    state = _get_renderer_state(pid)
    device = state["means"].device

    viewmat = torch.tensor(view_matrix, device=device, dtype=torch.float32).reshape(4, 4).unsqueeze(0)

    fy = height / (2.0 * math.tan(fov_y / 2.0))
    fx = fy
    cx, cy = width / 2.0, height / 2.0
    K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], device=device, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        rendered, _, _ = rasterization(
            means=state["means"],
            quats=state["quats"] / (state["quats"].norm(dim=-1, keepdim=True) + 1e-8),
            scales=torch.exp(state["scales"]),
            opacities=torch.sigmoid(state["opacities_logit"]),
            colors=state["sh0"].squeeze(1) + 0.5,
            viewmats=viewmat,
            Ks=K,
            width=width,
            height=height,
            packed=False,
        )

    img_np = (rendered.squeeze(0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img_np).save(buf, format="JPEG", quality=80)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# FastAPI app — built inside a function so imports only run on Modal
# ---------------------------------------------------------------------------


def create_web_app():
    import typing
    from fastapi import FastAPI, HTTPException, UploadFile, WebSocket, WebSocketDisconnect, File
    from fastapi.middleware.cors import CORSMiddleware

    web_app = FastAPI(title="Gaussian Capture")
    web_app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @web_app.get("/health")
    async def health():
        return {"status": "ok"}

    @web_app.post("/projects", status_code=201)
    async def create_project_endpoint(name: str = "Untitled"):
        pid = str(uuid4())
        status = {
            "id": pid,
            "name": name,
            "stage": "created",
            "progress": 0.0,
            "estimated_time_remaining": None,
            "error": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "frame_count": 0,
            "point_count": None,
        }
        _save_status(status)
        volume.commit()
        return status

    @web_app.post("/projects/create", status_code=201)
    async def create_project_json(body: dict):
        pid = str(uuid4())
        status = {
            "id": pid,
            "name": body.get("name", "Untitled"),
            "stage": "created",
            "progress": 0.0,
            "estimated_time_remaining": None,
            "error": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "frame_count": 0,
            "point_count": None,
        }
        _save_status(status)
        volume.commit()
        return status

    @web_app.get("/projects")
    async def list_projects_endpoint():
        volume.reload()
        return _list_projects()

    @web_app.get("/projects/{project_id}")
    async def get_project(project_id: str):
        volume.reload()
        status = _load_status(project_id)
        if status is None:
            raise HTTPException(404, "Project not found")
        return status

    @web_app.delete("/projects/{project_id}", status_code=204)
    async def delete_project_endpoint(project_id: str):
        import shutil
        d = _project_dir(project_id)
        if d.exists():
            shutil.rmtree(d)
        volume.commit()

    @web_app.post("/projects/{project_id}/frames")
    async def upload_frames(project_id: str, files: typing.List[UploadFile] = File(...)):
        status = _load_status(project_id)
        if status is None:
            raise HTTPException(404, "Project not found")

        frames_path = _frames_dir(project_id)
        saved = 0
        for f in files:
            if not f.filename:
                continue
            dest = frames_path / f.filename
            data = await f.read()
            dest.write_bytes(data)
            saved += 1

        status["frame_count"] = _frame_count(project_id)
        status["stage"] = "uploading"
        _save_status(status)
        volume.commit()

        return {"saved": saved, "total_frames": status["frame_count"]}

    @web_app.post("/projects/{project_id}/process", status_code=202)
    async def start_processing(project_id: str):
        volume.reload()
        status = _load_status(project_id)
        if status is None:
            raise HTTPException(404, "Project not found")

        if status["frame_count"] < 3:
            raise HTTPException(400, "Need at least 3 frames")

        if status["stage"] in ("training", "extractingFeatures"):
            raise HTTPException(409, "Already processing")

        status["stage"] = "queued"
        status["progress"] = 0
        status["error"] = None
        _save_status(status)
        volume.commit()

        run_pipeline.spawn(project_id)
        return status

    @web_app.websocket("/projects/{project_id}/render")
    async def render_stream(websocket: WebSocket, project_id: str):
        volume.reload()
        status = _load_status(project_id)
        if status is None or status.get("stage") != "complete":
            await websocket.close(code=4004, reason="Project not ready")
            return

        await websocket.accept()

        try:
            import torch
            state = _get_renderer_state(project_id)
            means = state["means"]
            await websocket.send_json({
                "type": "info",
                "point_count": len(means),
                "bbox_min": means.min(dim=0).values.tolist(),
                "bbox_max": means.max(dim=0).values.tolist(),
            })
        except FileNotFoundError as e:
            await websocket.send_json({"error": str(e)})
            await websocket.close(code=4004)
            return

        try:
            while True:
                raw = await websocket.receive_text()
                msg = json.loads(raw)

                if msg.get("type") == "pose":
                    jpeg = render_frame(
                        project_id,
                        view_matrix=msg["view_matrix"],
                        fov_y=msg.get("fov_y", 1.0472),
                        width=msg.get("width", 960),
                        height=msg.get("height", 540),
                    )
                    await websocket.send_bytes(jpeg)

                elif msg.get("type") == "ping":
                    await websocket.send_json({"type": "pong"})

        except WebSocketDisconnect:
            pass
        except Exception:
            logger.exception("Render error for %s", project_id)
            await websocket.close(code=1011)

    return web_app


# ---------------------------------------------------------------------------
# Modal functions
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    gpu="A10G",
    volumes={"/data": volume},
    timeout=3600,
)
def run_pipeline(project_id: str):
    """Background: runs COLMAP + 3DGS training for a project."""
    status = _load_status(project_id)
    if status is None:
        return

    try:
        status["stage"] = "extractingFeatures"
        status["progress"] = 0
        _save_status(status)
        volume.commit()

        sparse_dir = run_colmap(project_id)

        status["stage"] = "training"
        status["progress"] = 0
        _save_status(status)
        volume.commit()

        result = train_gaussians(
            sparse_dir=sparse_dir,
            images_dir=_frames_dir(project_id),
            output_dir=_model_dir(project_id),
        )

        status["stage"] = "complete"
        status["progress"] = 1.0
        status["point_count"] = result["point_count"]
        _save_status(status)
        volume.commit()

    except Exception as e:
        logger.exception("Pipeline failed for %s", project_id)
        status["stage"] = "failed"
        status["error"] = str(e)[:500]
        _save_status(status)
        volume.commit()


@app.function(
    image=image,
    gpu="A10G",
    volumes={"/data": volume},
    timeout=3600,
    scaledown_window=300,
)
@modal.concurrent(max_inputs=15)
@modal.asgi_app()
def web():
    """Serves the FastAPI app (REST + WebSocket) on a GPU container."""
    return create_web_app()
