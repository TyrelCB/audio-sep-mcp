"""
MCP server for ComfyUI MelBandRoFormer audio source separation.
Uses fastmcp for HTTP transport.
"""

import asyncio
import base64
import hashlib
import json
import os
import shutil
import time
import uuid
from pathlib import Path

import requests
from fastmcp import FastMCP

# ── Configuration ──────────────────────────────────────────────────────────────

COMFYUI_URL = os.environ.get("COMFYUI_URL", "http://localhost:8188")
MCP_PORT = int(os.environ.get("AUDIOSEP_MCP_PORT", "8765"))
WORKSPACE_DIR = Path(os.environ.get("AUDIOSEP_WORKSPACE", str(Path.home() / "Documents" / "audio-sep-output")))
WORKFLOW_PATH = os.environ.get(
    "AUDIOSEP_WORKFLOW_PATH",
    str(Path.home() / "ComfyUI" / "user" / "default" / "workflows" / "hermes_known_good" / "melband_roformer_vocals_instruments_preview.json"),
)
OUTPUT_RETENTION_DAYS = int(os.environ.get("AUDIOSEP_OUTPUT_RETENTION_DAYS", "30"))
ALLOWED_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".aac", ".m4a", ".mp4", ".webm"}

ARTIFACTS_DIR = Path(os.environ.get("AUDIOSEP_ARTIFACTS_DIR", str(WORKSPACE_DIR / "artifacts")))
JOB_STORE_DIR = Path(os.environ.get("AUDIOSEP_JOB_STORE", str(WORKSPACE_DIR / "job-store")))
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
JOB_STORE_DIR.mkdir(parents=True, exist_ok=True)

# ── MCP App ────────────────────────────────────────────────────────────────────

mcp = FastMCP("audio-sep-mcp")


# ── Helpers ────────────────────────────────────────────────────────────────────


def _job_id(prompt_id: str) -> str:
    return hashlib.sha256(prompt_id.encode()).hexdigest()[:16]


def _save_job(prompt_id: str, status: str, input_file: str, extra: dict = None) -> dict:
    jid = _job_id(prompt_id)
    job = {"prompt_id": prompt_id, "job_id": jid, "status": status,
           "input_file": input_file, "created_at": time.time(), **(extra or {})}
    with open(JOB_STORE_DIR / f"{jid}.json", "w") as f:
        json.dump(job, f, indent=2)
    return job


def _load_job(prompt_id: str):
    jid = _job_id(prompt_id)
    jp = JOB_STORE_DIR / f"{jid}.json"
    if jp.exists():
        with open(jp) as f:
            return json.load(f)
    return None


def _upload_audio(file_path: str) -> str:
    ext = Path(file_path).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported format: {ext}. Allowed: {sorted(ALLOWED_EXTENSIONS)}")
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Not found: {file_path}")
    dest = WORKSPACE_DIR / "uploads" / Path(file_path).name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(file_path, dest)
    return str(dest)


def _upload_to_comfyui(file_path: str) -> str:
    with open(file_path, "rb") as f:
        resp = requests.post(
            f"{COMFYUI_URL}/upload/image",
            files={"image": (os.path.basename(file_path), f, "application/octet-stream")},
            data={"type": "input", "overwrite": "true"},
        )
    resp.raise_for_status()
    return resp.json().get("name", os.path.basename(file_path))


def _build_prompt(audio_filename: str, model_name: str = "MelBandRoformer_fp16.safetensors") -> dict:
    with open(WORKFLOW_PATH) as f:
        workflow = json.load(f)
    nodes = {}
    for node in workflow["nodes"]:
        nid = str(node["id"])
        nodes[nid] = {"class_type": node["type"], "inputs": {},
                       "wv": node.get("widgets_values", [])}
    links = {}
    for l in workflow.get("links", []):
        links[l[0]] = (str(l[1]), l[2])
    for nid, node in nodes.items():
        orig = next((n for n in workflow["nodes"] if str(n["id"]) == nid), None)
        if not orig:
            continue
        for inp in orig.get("inputs", []):
            name = inp["name"]
            link_id = inp.get("link")
            if link_id is not None:
                parent = links.get(link_id)
                if parent:
                    node["inputs"][name] = [parent[0], parent[1]]
        wv = node["wv"]
        if wv:
            widget_inputs = [i["name"] for i in orig.get("inputs", []) if i.get("link") is None]
            for i, val in enumerate(wv):
                if i < len(widget_inputs) and val is not None:
                    nm = widget_inputs[i]
                    if nm not in node["inputs"]:
                        node["inputs"][nm] = val
    for nid, node in nodes.items():
        if node["class_type"] == "LoadAudio":
            node["inputs"] = {"audio": audio_filename}
        elif "ModelLoader" in node["class_type"]:
            node["inputs"]["model_name"] = model_name
    return {nid: {"class_type": v["class_type"], "inputs": v["inputs"]}
            for nid, v in nodes.items()}


def _download_and_save(prompt_id: str) -> list[str]:
    client_id = str(uuid.uuid4())
    deadline = time.time() + 600
    while time.time() < deadline:
        resp = requests.get(f"{COMFYUI_URL}/history/{prompt_id}", timeout=10)
        resp.raise_for_status()
        if prompt_id in resp.json():
            history = resp.json()[prompt_id]
            outputs = history.get("outputs", {})
            prompt_nodes = history.get("prompt", [None, None, {}])[2]

            # Map node id -> stem by tracing which output slot of the
            # MelBandRoFormerSampler feeds each downstream node (0=vocals, 1=instruments).
            sampler_ids = {nid for nid, n in prompt_nodes.items() if n.get("class_type") == "MelBandRoFormerSampler"}
            slot_to_stem = {0: "vocals", 1: "instruments"}
            stem_by_node = {}
            for nid, n in prompt_nodes.items():
                audio_input = n.get("inputs", {}).get("audio")
                if isinstance(audio_input, list) and len(audio_input) == 2 and audio_input[0] in sampler_ids:
                    stem_by_node[nid] = slot_to_stem.get(audio_input[1], f"track{audio_input[1]}")

            jid = _job_id(prompt_id)
            stem_dir = ARTIFACTS_DIR / jid
            stem_dir.mkdir(parents=True, exist_ok=True)
            names = []
            for nid, no in outputs.items():
                for ak in ["audio", "images"]:
                    for entry in no.get(ak, []):
                        fn = entry.get("filename", "")
                        sf = entry.get("subfolder", "")
                        at = entry.get("type", "output")
                        r = requests.get(f"{COMFYUI_URL}/view",
                                         params={"filename": fn, "subfolder": sf, "type": at})
                        if not r.ok:
                            continue
                        stem = stem_by_node.get(nid, Path(fn).stem)
                        _, ext = os.path.splitext(fn.lower())
                        if not ext:
                            ext = ".wav"
                        out_path = stem_dir / f"{stem}{ext}"
                        out_path.write_bytes(r.content)
                        names.append(out_path.name)
            return names
        time.sleep(2)
    return []


def _cleanup_old(max_days: int = OUTPUT_RETENTION_DAYS):
    cutoff = time.time() - (max_days * 86400)
    for d in ARTIFACTS_DIR.iterdir():
        if d.is_dir() and d.stat().st_mtime < cutoff:
            shutil.rmtree(d, ignore_errors=True)


# ── Tools ──────────────────────────────────────────────────────────────────────


@mcp.tool()
def audiosep_health() -> str:
    """Check if ComfyUI backend is reachable."""
    try:
        resp = requests.get(f"{COMFYUI_URL}/system_stats", timeout=5)
        if resp.ok:
            stats = resp.json()
            pyv = stats.get("py_version", {})
            sysinfo = stats.get("system", {})
            return f"ComfyUI reachable. Python: {pyv.get('number', '?')}, OS: {sysinfo.get('os', '?')}"
        return f"ComfyUI returned status {resp.status_code}"
    except requests.exceptions.ConnectionError:
        return f"ComfyUI unreachable at {COMFYUI_URL}"
    except Exception as e:
        return f"Health check failed: {e}"


@mcp.tool()
def audiosep_list_models() -> str:
    """List available MelBandRoFormer models from ComfyUI."""
    try:
        resp = requests.get(f"{COMFYUI_URL}/object_info", timeout=5)
        if not resp.ok:
            return "Failed to get ComfyUI object info"
        info = resp.json()
        models = []
        for nt, ni in info.items():
            if "MelBand" in nt or "melband" in nt:
                required = ni.get("input", {}).get("required", {})
                spec = required.get("model_name")
                if spec and isinstance(spec[0], list):
                    models = spec[0]
        if models:
            return f"Available models ({len(models)}):\n" + "\n".join(f"  - {m}" for m in models)
        return "MelBandRoFormer nodes not found. Place .safetensors models in ComfyUI/models/diffusion_models/"
    except Exception as e:
        return f"Model listing failed: {e}"


@mcp.tool()
def audiosep_start_job(file_path: str, model_name: str = "MelBandRoformer_fp16.safetensors") -> str:
    """Submit an audio file for source separation via ComfyUI MelBandRoFormer.

    Args:
        file_path: Path to audio file (wav, mp3, flac, ogg, aac, m4a, mp4, webm)
        model_name: Optional model override (default: fp16 model)
    """
    try:
        local = _upload_audio(file_path)
        uploaded = _upload_to_comfyui(local)
        prompt = _build_prompt(uploaded, model_name)
        client_id = str(uuid.uuid4())
        resp = requests.post(
            f"{COMFYUI_URL}/prompt",
            json={"prompt": prompt, "client_id": client_id},
        )
        resp.raise_for_status()
        prompt_id = resp.json()["prompt_id"]
        job = _save_job(prompt_id, "running", file_path)
        return (f"Job submitted.\n"
                f"  prompt_id: {prompt_id}\n"
                f"  job_id: {job['job_id']}\n"
                f"  input: {file_path}\n"
                f"  model: {model_name}\n"
                f"Use audiosep_get_job with prompt_id to check progress.")
    except ValueError as e:
        return f"Error: {e}"
    except FileNotFoundError as e:
        return f"Error: {e}"
    except requests.exceptions.ConnectionError:
        return f"Cannot connect to ComfyUI at {COMFYUI_URL}"
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"


@mcp.tool()
def audiosep_get_job(prompt_id: str) -> str:
    """Get job status/results by prompt_id.

    Args:
        prompt_id: ComfyUI prompt_id from audiosep_start_job
    """
    if not prompt_id:
        return "Error: prompt_id is required"
    job = _load_job(prompt_id)
    if not job:
        return f"Job not found for prompt_id: {prompt_id}"

    try:
        resp = requests.get(f"{COMFYUI_URL}/history/{prompt_id}", timeout=10)
        resp.raise_for_status()
        if prompt_id in resp.json():
            # Completed
            names = _download_and_save(prompt_id)
            if names:
                job["status"] = "completed"
                job["artifacts"] = names
                job["completed_at"] = time.time()
                _save_job(prompt_id, "completed", job["input_file"],
                          {"artifacts": names, "completed_at": job["completed_at"]})
                return (f"Job {job['job_id']}: completed\n"
                        f"  artifacts: {', '.join(names)}\n"
                        f"  saved to: {ARTIFACTS_DIR}/{job['job_id']}/")
            return f"Job {job['job_id']}: completed (no audio output detected)"
        else:
            # Still running
            return (f"Job {job['job_id']}: running\n"
                    f"  prompt_id: {prompt_id}\n"
                    f"  input: {job['input_file']}\n"
                    f"  created: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(job['created_at']))}")
    except Exception as e:
        return f"Job {job['job_id']}: error: {e}"


@mcp.tool()
def audiosep_cancel_job(prompt_id: str) -> str:
    """Cancel a running job by prompt_id.

    Args:
        prompt_id: ComfyUI prompt_id of the job to cancel
    """
    if not prompt_id:
        return "Error: prompt_id is required"
    job = _load_job(prompt_id)
    if not job:
        return f"Job not found for prompt_id: {prompt_id}"
    job["status"] = "cancelled"
    job["cancelled_at"] = time.time()
    _save_job(prompt_id, "cancelled", job["input_file"],
              {"cancelled_at": job["cancelled_at"]})
    return f"Job {job['job_id']} cancelled."


@mcp.tool()
def audiosep_list_artifacts() -> str:
    """List all stored separation artifacts grouped by job."""
    jobs = []
    for d in sorted(ARTIFACTS_DIR.iterdir()):
        if d.is_dir() and d.name not in ("uploads", "job-store"):
            files = [f.name for f in d.iterdir() if f.is_file()]
            if files:
                jobs.append({"job_id": d.name, "files": files,
                             "modified": time.ctime(d.stat().st_mtime)})
    if not jobs:
        return "No artifacts found."
    lines = [f"Jobs ({len(jobs)}):"]
    for j in jobs:
        lines.append(f"  {j['job_id']}: {', '.join(j['files'])}  ({j['modified']})")
    return "\n".join(lines)


@mcp.tool()
def audiosep_get_artifact(artifact_name: str, job_id: str = "") -> str:
    """Download an artifact by name. Returns base64-encoded audio content.

    Args:
        artifact_name: Filename (e.g. 'vocals.wav', 'instruments.flac')
        job_id: Optional job_id to scope the search
    """
    if not artifact_name:
        return "Error: artifact_name is required"
    search_dirs = [ARTIFACTS_DIR / job_id] if job_id else [ARTIFACTS_DIR / d for d in ARTIFACTS_DIR.iterdir() if d.is_dir()]
    for d in search_dirs:
        candidate = d / artifact_name
        if candidate.is_file():
            data = base64.b64encode(candidate.read_bytes()).decode()
            return f"data:audio/wav;base64,{data}"
    return f"Artifact not found: {artifact_name}" + (f" (in job {job_id})" if job_id else "")


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    _cleanup_old()
    print(f"Audio Separation MCP Server", flush=True)
    print(f"  ComfyUI: {COMFYUI_URL}", flush=True)
    print(f"  Port: {MCP_PORT}", flush=True)
    print(f"  Workspace: {WORKSPACE_DIR}", flush=True)
    mcp.run(transport="streamable-http", host="0.0.0.0", port=MCP_PORT, stateless_http=True)
