"""
Gradio UI for audio source separation via MelBandRoFormer ComfyUI backend.
"""

import json
import os
import time
import uuid
import requests
import gradio as gr
from pathlib import Path

COMFYUI_URL = os.environ.get("COMFYUI_URL", "http://localhost:8188")
OUTPUT_DIR = Path(os.environ.get("AUDIOSEP_OUTPUT_DIR", str(Path.home() / "Documents" / "audio-sep-output" / "gradio")))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
WORKFLOW_PATH = os.environ.get(
    "AUDIOSEP_WORKFLOW_PATH",
    str(Path.home() / "ComfyUI" / "user" / "default" / "workflows" / "hermes_known_good" / "melband_roformer_vocals_instruments_preview.json"),
)

job_history = {}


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


def health_check() -> str:
    """Check whether the ComfyUI backend is reachable.

    Returns:
        str: Health status message including ComfyUI's Python version and OS.
    """
    try:
        resp = requests.get(f"{COMFYUI_URL}/system_stats", timeout=5)
        if resp.ok:
            stats = resp.json()
            return f"✅ ComfyUI reachable\nPID: {stats.get('py_version', {}).get('number', '?')}\nMemory: {stats.get('system', {}).get('os', '?')}"
        return f"⚠️ ComfyUI returned status {resp.status_code}"
    except Exception as e:
        return f"❌ ComfyUI unreachable: {e}"


def separate_audio(audio_file: str, model_name: str = "MelBandRoformer_fp16.safetensors") -> tuple:
    """Separate vocals and instruments from an audio file using ComfyUI MelBandRoFormer.

    Args:
        audio_file (str): Path to the input audio file (wav, mp3, flac, etc).
        model_name (str): MelBandRoFormer model checkpoint to use.

    Returns:
        tuple: (vocals_path, instruments_path, status_message)
    """
    if audio_file is None:
        return None, None, "Please upload an audio file."

    job_id = str(uuid.uuid4())[:8]

    try:
        # Upload to ComfyUI
        with open(audio_file, "rb") as f:
            resp = requests.post(
                f"{COMFYUI_URL}/upload/image",
                files={"image": (os.path.basename(audio_file), f, "application/octet-stream")},
                data={"type": "input", "overwrite": "true"},
            )
        resp.raise_for_status()
        uploaded_name = resp.json().get("name", os.path.basename(audio_file))

        prompt = _build_prompt(uploaded_name, model_name)

        # Queue
        client_id = str(uuid.uuid4())
        resp = requests.post(
            f"{COMFYUI_URL}/prompt",
            json={"prompt": prompt, "client_id": client_id},
        )
        resp.raise_for_status()
        prompt_id = resp.json()["prompt_id"]

        job_history[job_id] = {"prompt_id": prompt_id, "status": "running", "start": time.time()}

        # Wait for completion
        deadline = time.time() + 600
        while time.time() < deadline:
            resp = requests.get(f"{COMFYUI_URL}/history/{prompt_id}")
            if prompt_id in resp.json():
                # Completed — download outputs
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
                        stem_by_node[nid] = slot_to_stem.get(audio_input[1])

                vocals_path = None
                instruments_path = None

                for nid, node_out in outputs.items():
                    stem = stem_by_node.get(nid)
                    if stem is None:
                        continue
                    for audio_list_key in ["audio", "images"]:
                        for entry in node_out.get(audio_list_key, []):
                            fname = entry.get("filename", "")
                            subfolder = entry.get("subfolder", "")
                            atype = entry.get("type", "output")

                            resp2 = requests.get(
                                f"{COMFYUI_URL}/view",
                                params={"filename": fname, "subfolder": subfolder, "type": atype},
                            )
                            if not resp2.ok:
                                continue
                            out_path = OUTPUT_DIR / f"{job_id}_{stem}{Path(fname).suffix or '.wav'}"
                            out_path.write_bytes(resp2.content)
                            if stem == "vocals":
                                vocals_path = out_path
                            elif stem == "instruments":
                                instruments_path = out_path

                if vocals_path or instruments_path:
                    job_history[job_id]["status"] = "completed"
                    return (
                        str(vocals_path) if vocals_path else None,
                        str(instruments_path) if instruments_path else None,
                        f"✅ Done! ({int(time.time() - job_history[job_id]['start'])}s)",
                    )

                job_history[job_id]["status"] = "completed_no_audio"
                return None, None, f"⚠️ Job completed but no audio output detected. prompt_id: {prompt_id}"

            time.sleep(2)

        job_history[job_id]["status"] = "timeout"
        return None, None, "❌ Timeout after 10 minutes"

    except Exception as e:
        return None, None, f"❌ Error: {e}"


def get_available_models() -> list:
    """Get list of available MelBandRoFormer models from ComfyUI."""
    fallback = ["MelBandRoformer_fp16.safetensors"]
    try:
        resp = requests.get(f"{COMFYUI_URL}/object_info", timeout=5)
        if not resp.ok:
            return fallback

        info = resp.json()
        for node_type, node_info in info.items():
            if "MelBand" in node_type or "melband" in node_type:
                required = node_info.get("input", {}).get("required", {})
                spec = required.get("model_name")
                if spec and isinstance(spec[0], list):
                    return spec[0]
        return fallback
    except Exception:
        return fallback


with gr.Blocks(title="Audio Source Separation") as demo:
    gr.Markdown("# 🎵 Audio Source Separation")
    gr.Markdown("Split audio into vocals and instruments using Mel-Band RoFormer via ComfyUI.")

    with gr.Row():
        with gr.Column(scale=2):
            audio_input = gr.Audio(type="filepath", label="Upload Audio")
            model_dropdown = gr.Dropdown(
                label="Model",
                choices=get_available_models(),
                value="MelBandRoformer_fp16.safetensors",
            )
            start_btn = gr.Button("Separate", variant="primary")
        with gr.Column(scale=1):
            status = gr.Textbox(label="Status", interactive=False)

    with gr.Row():
        vocals_out = gr.Audio(label="🎤 Vocals", type="filepath")
        instruments_out = gr.Audio(label="🎸 Instruments", type="filepath")

    start_btn.click(
        fn=separate_audio,
        inputs=[audio_input, model_dropdown],
        outputs=[vocals_out, instruments_out, status],
        api_name="separate_audio",
    )

    health_btn = gr.Button("Check ComfyUI Status")
    health_out = gr.Textbox(label="Health", interactive=False)
    health_btn.click(fn=health_check, outputs=health_out, api_name="health_check")

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=8767,
        allowed_paths=[str(OUTPUT_DIR)],
        mcp_server=True,
        pwa=True,
    )
