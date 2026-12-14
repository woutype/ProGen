"""ComfyUI HTTP client, SDXL + PuLID workflow builder, Kaggle launcher, and local demo preview."""

import base64
import concurrent.futures
from dataclasses import dataclass, field
import hashlib
import http.client
from io import BytesIO
import json
import math
import mimetypes
import os
from pathlib import Path
import random
import re
import shutil
import socket
import ssl
import struct
import subprocess
import textwrap
import threading
import time
from typing import Any, Callable
import urllib.parse
import uuid

from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

from vinu.models import QUALITY_TIERS, clamp_local_tier
from vinu.smart_refs import fix_keyboard_layout, resolve_prompt_people
from vinu.version import APP_VERSION

# Native SDXL bucket resolutions (~1 MP, multiples of 64)
ASPECT_SIZES: dict[str, tuple[int, int]] = {
    "3:4": (832, 1152),
    "1:1": (1024, 1024),
    "16:9": (1344, 768),
}

# Native SD 1.5 bucket resolutions (fast on any PC / CPU / 2-4 GB VRAM)
SD15_ASPECT_SIZES: dict[str, tuple[int, int]] = {
    "3:4": (512, 704),
    "1:1": (512, 512),
    "16:9": (768, 448),
}

QUALITY_PRESETS: dict[str, dict[str, Any]] = {
    "Быстро": {
        "steps": 18,
        "cfg": 4.5,
        "detail_steps": 0,
        "hires": False,
        "use_face_detailer": False,
        "use_hand_detailer": False,
        "use_detail_lora": False,
        "use_instantid": False,
        "use_lightning": True,
        "detail_lora_strength": 0.0,
        "pag_scale": 0.0,
    },
    "Среднее": {
        "steps": 28,
        "cfg": 4.8,
        "detail_steps": 16,
        "hires": False,
        "use_face_detailer": True,
        "use_hand_detailer": False,
        "use_detail_lora": True,
        "use_instantid": False,
        "use_lightning": False,
        "detail_lora_strength": 0.45,
        "pag_scale": 2.0,
    },
    "Макс": {
        "steps": 30,
        "cfg": 5.0,
        "detail_steps": 18,
        "hires": True,
        "use_face_detailer": True,
        "use_hand_detailer": True,
        "use_detail_lora": True,
        "use_instantid": True,
        "use_lightning": False,
        "detail_lora_strength": 0.58,
        "pag_scale": 2.0,
    },
}

DEFAULT_NEGATIVE_PROMPT = (
    "blurry, low quality, worst quality, jpeg artifacts, watermark, signature, text, logo, "
    "cropped head, cut off person, out of frame, half face at edge, duplicate person, twin, clone, same face, "
    "deformed, disfigured, bad anatomy, extra limbs, fused limbs, extra legs, extra arms, "
    "extra fingers, fused fingers, mutated hands, malformed hands, plastic skin, "
    "asymmetric eyes, cross-eyed, weird teeth, waxy face"
)

DEFAULT_CHECKPOINT = "RealVisXL_V5.0_fp16.safetensors"
DEFAULT_SD15_CHECKPOINT = "Realistic_Vision_V5.1_fp16-no-ema.safetensors"
DEFAULT_SD15_VAE = "vae-ft-mse-840000-ema-pruned.safetensors"
DEFAULT_FLUX_CHECKPOINT = "flux1-dev-fp8.safetensors"
DEFAULT_VAE_FILE = "sdxl_vae_fp16_fix.safetensors"
DEFAULT_DETAIL_LORA = "add-detail-xl.safetensors"
DEFAULT_LIGHTNING_LORA = "sdxl_lightning_4step_lora.safetensors"
DEFAULT_UPSCALER_FILE = "4x_NMKD-Siax_200k.pth"
DEFAULT_PULID_FILE = "ip-adapter_pulid_sdxl_fp16.safetensors"
DEFAULT_IPADAPTER_FILE = "ip-adapter-plus_sdxl_vit-h.safetensors"
DEFAULT_CLIP_VISION_FILE = "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"
DEFAULT_INSTANTID_FILE = "ip-adapter.bin"
DEFAULT_INSTANTID_CONTROLNET = "instantid_controlnet_sdxl.safetensors"
DEFAULT_FACE_BBOX = "bbox/face_yolov8m.pt"
DEFAULT_HAND_BBOX = "bbox/hand_yolov8s.pt"
DEFAULT_SAM_MODEL = "sam_vit_b_01ec64.pth"
_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
_STYLE_HINTS_RE = re.compile(
    r"\b(anime|cartoon|3d|render|painting|watercolor|sketch|drawing|comic|pixel|oil|illustration|cgi)\b",
    re.IGNORECASE,
)


def resolve_aspect_size(aspect: str, ref_images: list[str] | None = None) -> tuple[int, int]:
    """Return an SDXL-native (width, height) multiple of 64; preserves ref aspect for 'Исх.'."""
    if aspect == "Исх." and ref_images:
        for ref_path in ref_images:
            p = Path(ref_path)
            if p.is_file():
                try:
                    with Image.open(p) as raw_img:
                        img = ImageOps.exif_transpose(raw_img)
                        ow, oh = img.size
                    if ow > 0 and oh > 0:
                        ratio = max(0.45, min(2.25, ow / oh))
                        target_area = 1024 * 1024
                        w = int(round(math.sqrt(target_area * ratio) / 64.0)) * 64
                        h = int(round((w / ratio) / 64.0)) * 64
                        w = max(512, min(1536, w))
                        h = max(512, min(1536, h))
                        return (w, h)
                except Exception:
                    continue
    return ASPECT_SIZES.get(aspect, (832, 1152))


def _enhance_prompt_for_sdxl(prompt: str, *, multi_subject: bool = False) -> str:
    """Universal system composition & quality prompt applied cleanly to every generation."""
    cleaned = prompt.strip()
    if not cleaned:
        return cleaned
    is_stylized = bool(_STYLE_HINTS_RE.search(cleaned))
    if multi_subject:
        comp_cue = (
            "medium wide group shot, well-composed balanced framing, every person completely visible inside the frame "
            "from head to waist with comfortable margins, clear unobstructed faces, natural interaction"
        )
    else:
        comp_cue = (
            "well-composed balanced framing, subject completely inside the frame, natural proportions"
        )
    if is_stylized:
        return f"{cleaned}, {comp_cue}, masterpiece, high detail"
    return (
        f"{cleaned}, {comp_cue}, realistic candid photograph, natural lighting, "
        "sharp focus on faces, detailed skin texture, 50mm lens"
    )


def _rewrite_cameraman_in_frame_ru(text: str) -> str:
    """Keep a subject described as 'фоткает/фотографирует' visibly inside the frame holding a camera."""
    out = re.sub(
        r"\b(?:его|её|ее|их)\s+(?:фоткает|фотографирует|снимает(?:\s+на\s+(?:камеру|телефон|фотоаппарат))?)\b",
        "стоит рядом в кадре с фотоаппаратом в руках",
        text,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\b(?:фоткает|фотографирует|снимает\s+на\s+(?:камеру|телефон|фотоаппарат))(?:\s+(?:его|её|ее|их))?\b",
        "стоит рядом в кадре с фотоаппаратом в руках",
        out,
        flags=re.IGNORECASE,
    )
    return out


def _build_multiperson_global_prompt(
    translated_prompt: str,
    subject_names: list[str],
    subject_roles: list[str],
) -> str:
    """Build a global scene prompt that places all N subjects visibly in frame WITHOUT celebrity CLIP token bleeding."""
    scene = re.sub(
        r"\b(?:is\s+|are\s+)?(?:taking\s+a\s+(?:photo|picture|shot)|photographing)(?:\s+of\s+(?:him|her|them))?\b",
        "standing visible in frame holding a camera",
        translated_prompt,
        flags=re.IGNORECASE,
    )
    n = min(len(subject_names), 4)
    if n < 2:
        return scene
    roles = [subject_roles[i] if i < len(subject_roles) and subject_roles[i] else "person" for i in range(n)]
    if n == 2:
        anchors = [f"the {roles[0]} on the left", f"the {roles[1]} on the right"]
        header = f"Two distinct people clearly visible side by side inside the camera frame: {anchors[0]} and {anchors[1]}."
    elif n == 3:
        anchors = [
            f"the {roles[0]} on the left",
            f"the {roles[1]} in the center",
            f"the {roles[2]} on the right",
        ]
        header = (
            f"Three distinct people all clearly visible inside the camera frame from left to right: "
            f"{anchors[0]}, {anchors[1]}, and {anchors[2]}."
        )
    else:
        anchors = [
            f"the first {roles[0]} on the far left",
            f"the second {roles[1]} on the center-left",
            f"the third {roles[2]} on the center-right",
            f"the fourth {roles[3]} on the far right",
        ][:n]
        header = (
            "Four distinct people all clearly visible inside the camera frame side by side from left to right: "
            + ", ".join(anchors)
            + "."
        )

    # Replace canonical celebrity names (and distinctive surname tokens) in global prompt so famous CLIP
    # tokens (e.g. "Vladimir Putin") never bleed onto other people's bodies/faces across the canvas.
    for idx in range(n):
        cname = subject_names[idx].strip()
        if not cname or cname.startswith("the person"):
            continue
        scene = re.sub(re.escape(cname), anchors[idx], scene, flags=re.IGNORECASE)
        for part in re.findall(r"[A-Za-z]{5,}", cname):
            if part.lower() not in ("person", "photo", "woman", "character"):
                scene = re.sub(rf"\b{re.escape(part)}\b", anchors[idx], scene, flags=re.IGNORECASE)

    return f"{header} {scene}"

ACCENT_HEX_MAP: dict[str, str] = {
    "emerald": "#10B981",
    "cobalt": "#3B82F6",
    "coral": "#F43F5E",
}

FONT_CANDIDATES_REGULAR = (
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
)
FONT_CANDIDATES_BOLD = (
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
)

KAGGLE_SCRIPT_PLACEHOLDER = r'''# ==============================================================================
# ProGen Ultra 19GB — Максимальное качество на Kaggle GPU и Google Colab
# Стек (~17.6 GB, жёсткий лимит <= 19.0 GB на Kaggle):
#   RealVisXL V5.0 + VAE FP16-Fix + Add-Detail LoRA + Lightning LoRA
#   + PuLID + InstantID (Adapter + ControlNet) + IP-Adapter Plus + CLIP-ViT-H
#   + 4x NMKD-Siax Upscaler + Face & Hand Detailer + SAM ViT-B + cloudflared
#   + Автоудаление сгенерированных фото и референсов с сервера после сохранения на ПК
# Вставь в одну ячейку Kaggle (GPU T4 x2 / P100, Internet: On) или Google Colab (GPU T4)
# ==============================================================================
import concurrent.futures
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

IS_KAGGLE = os.path.exists("/kaggle/working")
WORKDIR = "/kaggle/working/ComfyUI" if IS_KAGGLE else "/content/ComfyUI"
BUDGET_ROOT = "/kaggle/working" if IS_KAGGLE else "/content"
CACHE_ROOT = "/tmp/vinu_cache"
OUTPUT_DIR = "/tmp/vinu_comfy_output"
TEMP_DIR = "/tmp/vinu_comfy_temp"
MAX_BUDGET_GB = 19.0

# Выносим кэши HuggingFace/Torch/outputs в /tmp, чтобы не тратить 19 ГБ квоту /kaggle/working
for d in (
    f"{CACHE_ROOT}/hf",
    f"{CACHE_ROOT}/torch",
    f"{CACHE_ROOT}/xdg",
    f"{CACHE_ROOT}/tmp",
    OUTPUT_DIR,
    TEMP_DIR,
):
    os.makedirs(d, exist_ok=True)

os.environ["HF_HOME"] = f"{CACHE_ROOT}/hf"
os.environ["TORCH_HOME"] = f"{CACHE_ROOT}/torch"
os.environ["XDG_CACHE_HOME"] = f"{CACHE_ROOT}/xdg"
os.environ["TMPDIR"] = f"{CACHE_ROOT}/tmp"
os.environ["PIP_NO_CACHE_DIR"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def run(cmd):
    print(f"\n>>> {cmd}")
    subprocess.run(cmd, shell=True, check=True)


def dir_size_gb(path):
    if not os.path.exists(path):
        return 0.0
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            fp = os.path.join(root, fn)
            try:
                if not os.path.islink(fp):
                    total += os.path.getsize(fp)
            except OSError:
                pass
    return total / 1_000_000_000


def strip_git(repo_dir):
    git_dir = os.path.join(repo_dir, ".git")
    if os.path.isdir(git_dir):
        shutil.rmtree(git_dir, ignore_errors=True)


# 1. Установка ComfyUI и нод (без .git, экономит ~200 MB в /kaggle/working)
REPOS = [
    (WORKDIR, "https://github.com/comfyanonymous/ComfyUI.git"),
    (f"{WORKDIR}/custom_nodes/ComfyUI_PuLID", "https://github.com/cubiq/PuLID_ComfyUI.git"),
    (f"{WORKDIR}/custom_nodes/ComfyUI_IPAdapter_plus", "https://github.com/cubiq/ComfyUI_IPAdapter_plus.git"),
    (f"{WORKDIR}/custom_nodes/ComfyUI_InstantID", "https://github.com/cubiq/ComfyUI_InstantID.git"),
    (f"{WORKDIR}/custom_nodes/ComfyUI-Impact-Pack", "https://github.com/ltdrdata/ComfyUI-Impact-Pack.git"),
    (f"{WORKDIR}/custom_nodes/ComfyUI-Impact-Subpack", "https://github.com/ltdrdata/ComfyUI-Impact-Subpack.git"),
]

for target_dir, repo_url in REPOS:
    if not os.path.exists(target_dir):
        run(f"git clone --depth 1 --single-branch {repo_url} {target_dir}")
        strip_git(target_dir)

run(
    f"{sys.executable} -m pip install --no-cache-dir -q -r {WORKDIR}/requirements.txt "
    "insightface onnxruntime-gpu facexlib timm einops ftfy "
    "ultralytics scikit-image piexif segment-anything"
)

# 2. Каталоги моделей
for sub in (
    "checkpoints",
    "vae",
    "loras",
    "pulid",
    "ipadapter",
    "clip_vision",
    "instantid",
    "controlnet",
    "upscale_models",
    "insightface/models",
    "ultralytics/bbox",
    "sams",
):
    os.makedirs(f"{WORKDIR}/models/{sub}", exist_ok=True)

# (rel_path, url, approx_gb, label) — приоритет от базовых к максимальным
MODELS = [
    (
        "models/checkpoints/RealVisXL_V5.0_fp16.safetensors",
        "https://huggingface.co/SG161222/RealVisXL_V5.0/resolve/main/RealVisXL_V5.0_fp16.safetensors",
        6.94,
        "RealVisXL V5.0",
    ),
    (
        "models/vae/sdxl_vae_fp16_fix.safetensors",
        "https://huggingface.co/madebyollin/sdxl-vae-fp16-fix/resolve/main/sdxl_vae.safetensors",
        0.34,
        "SDXL VAE FP16-Fix",
    ),
    (
        "models/loras/add-detail-xl.safetensors",
        "https://huggingface.co/LyliaEngine/add-detail-xl/resolve/main/add-detail-xl.safetensors",
        0.23,
        "Add-Detail XL LoRA",
    ),
    (
        "models/loras/sdxl_lightning_4step_lora.safetensors",
        "https://huggingface.co/ByteDance/SDXL-Lightning/resolve/main/sdxl_lightning_4step_lora.safetensors",
        0.39,
        "SDXL Lightning 4-step LoRA",
    ),
    (
        "models/pulid/ip-adapter_pulid_sdxl_fp16.safetensors",
        "https://huggingface.co/huchenlei/ipadapter_pulid/resolve/main/ip-adapter_pulid_sdxl_fp16.safetensors",
        0.92,
        "PuLID SDXL",
    ),
    (
        "models/upscale_models/4x_NMKD-Siax_200k.pth",
        "https://huggingface.co/GraydientPlatformAPI/safetensor-upscalers/resolve/main/4x_NMKD-Siax_200k.pth",
        0.07,
        "4x NMKD-Siax Upscaler",
    ),
    (
        "models/ultralytics/bbox/face_yolov8m.pt",
        "https://huggingface.co/Bingsu/adetailer/resolve/main/face_yolov8m.pt",
        0.05,
        "FaceDetailer YOLO",
    ),
    (
        "models/ultralytics/bbox/hand_yolov8s.pt",
        "https://huggingface.co/Bingsu/adetailer/resolve/main/hand_yolov8s.pt",
        0.02,
        "HandDetailer YOLO",
    ),
    (
        "models/sams/sam_vit_b_01ec64.pth",
        "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
        0.38,
        "SAM ViT-B",
    ),
    (
        "models/ipadapter/ip-adapter-plus_sdxl_vit-h.safetensors",
        "https://huggingface.co/h94/IP-Adapter/resolve/main/sdxl_models/ip-adapter-plus_sdxl_vit-h.safetensors",
        0.85,
        "IP-Adapter Plus SDXL",
    ),
    (
        "models/clip_vision/CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors",
        "https://huggingface.co/h94/IP-Adapter/resolve/main/models/image_encoder/model.safetensors",
        2.53,
        "CLIP ViT-H-14",
    ),
    (
        "models/instantid/ip-adapter.bin",
        "https://huggingface.co/InstantX/InstantID/resolve/main/ip-adapter.bin",
        1.69,
        "InstantID Adapter",
    ),
    (
        "models/controlnet/instantid_controlnet_sdxl.safetensors",
        "https://huggingface.co/InstantX/InstantID/resolve/main/ControlNetModel/diffusion_pytorch_model.safetensors",
        2.50,
        "InstantID ControlNet",
    ),
]


def download_one(item):
    rel_path, url, approx_gb, label = item
    dst = f"{WORKDIR}/{rel_path}"
    if os.path.isfile(dst) and os.path.getsize(dst) > 1_000_000:
        print(f"[OK] {label} уже на диске")
        return True
    used = dir_size_gb(BUDGET_ROOT)
    if IS_KAGGLE and used + approx_gb > MAX_BUDGET_GB:
        print(f"[SKIP] {label} ({approx_gb:.2f} GB): превысит лимит {MAX_BUDGET_GB:.1f} GB (занято {used:.2f} GB)")
        return False
    print(f"[DL] {label} (~{approx_gb:.2f} GB)...")
    cmd = ["wget", "-c", "-q", "--tries=3", "--timeout=30", "-O", f"{dst}.part", url]
    res = subprocess.run(cmd, check=False)
    if res.returncode == 0 and os.path.isfile(f"{dst}.part") and os.path.getsize(f"{dst}.part") > 0:
        os.replace(f"{dst}.part", dst)
        print(f"[OK] {label} загружен ({os.path.getsize(dst) / 1_000_000_000:.2f} GB)")
        return True
    if os.path.exists(f"{dst}.part"):
        os.remove(f"{dst}.part")
    print(f"[WARN] Не удалось загрузить {label}")
    return False


# InsightFace antelopev2 (общий для PuLID и InstantID, распаковка через /tmp)
antelope_dir = f"{WORKDIR}/models/insightface/models/antelopev2"
if not (os.path.isdir(antelope_dir) and any(os.scandir(antelope_dir))):
    run(
        "wget -c -q -O /tmp/antelopev2.zip "
        "https://huggingface.co/MonsterMMORPG/tools/resolve/main/antelopev2.zip && "
        f"unzip -qo /tmp/antelopev2.zip -d {WORKDIR}/models/insightface/models && "
        "rm -f /tmp/antelopev2.zip"
    )
    nested = os.path.join(antelope_dir, "antelopev2")
    if os.path.isdir(nested):
        for fn in os.listdir(nested):
            shutil.move(os.path.join(nested, fn), os.path.join(antelope_dir, fn))
        shutil.rmtree(nested, ignore_errors=True)

# Параллельная докачка моделей (3 потока) с контролем 19 GB лимита
small_models = [m for m in MODELS if m[2] < 1.5]
large_models = [m for m in MODELS if m[2] >= 1.5]

with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
    list(ex.map(download_one, small_models))

for item in large_models:
    download_one(item)

used_gb = dir_size_gb(BUDGET_ROOT)
print(f"\n>>> Итого занято в {BUDGET_ROOT}: {used_gb:.2f} GB" + (f" / {MAX_BUDGET_GB:.1f} GB" if IS_KAGGLE else ""))

# 2.5. Встроенный мост ProGen: автоудаление временных файлов (POST /progen/cleanup)
#      + живой HTTP-прогресс (GET /progen/progress) + вывод прогресса в консоль сервера
cleanup_node_dir = f"{WORKDIR}/custom_nodes/progen_ephemeral_cleanup"
os.makedirs(cleanup_node_dir, exist_ok=True)
with open(f"{cleanup_node_dir}/__init__.py", "w", encoding="utf-8") as _cf:
    _cf.write(
        """from pathlib import Path
import time
from aiohttp import web
import folder_paths
from server import PromptServer

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

_PROGRESS_LOG = "/tmp/progen_live.log"
_PROGRESS_STATE = {}
_LAST_LOG_KEY = {}

def _log_live(msg: str) -> None:
    try:
        with open(_PROGRESS_LOG, "a", encoding="utf-8") as f:
            f.write(msg + "\\n")
            f.flush()
    except OSError:
        pass

def _install_progress_hook() -> None:
    srv = getattr(PromptServer, "instance", None)
    if srv is None or getattr(srv, "_progen_hooked", False):
        return
    orig_send_sync = srv.send_sync

    def _wrapped_send_sync(event, data, sid=None):
        try:
            if isinstance(data, dict):
                pid = str(data.get("prompt_id") or "")
                if event == "executing" and pid:
                    node = data.get("node")
                    st = _PROGRESS_STATE.setdefault(pid, {"node": None, "value": 0, "max": 0, "done": False, "error": "", "ts": 0.0})
                    st["node"] = str(node) if node is not None else None
                    st["ts"] = time.time()
                    if node is None:
                        st["done"] = True
                        _log_live(f"[ProGen] Задача {pid[:8]} — генерация завершена (100%)")
                    else:
                        st["value"] = 0
                        st["max"] = 0
                        _log_live(f"[ProGen] Задача {pid[:8]} — этап ноды #{node}")
                elif event == "progress" and pid:
                    val = int(data.get("value") or 0)
                    mx = max(1, int(data.get("max") or 1))
                    node = data.get("node")
                    st = _PROGRESS_STATE.setdefault(pid, {"node": None, "value": 0, "max": 0, "done": False, "error": "", "ts": 0.0})
                    if node is not None:
                        st["node"] = str(node)
                    st["value"] = val
                    st["max"] = mx
                    st["ts"] = time.time()
                    pct = int(round((val / mx) * 100))
                    key = (pid, st["node"], val)
                    if _LAST_LOG_KEY.get(pid) != key and (val == 1 or val == mx or val % max(1, mx // 6) == 0):
                        _LAST_LOG_KEY[pid] = key
                        _log_live(f"[ProGen] Задача {pid[:8]} | Нода #{st['node'] or '?'}: шаг {val}/{mx} ({pct}%)")
                elif event == "progress_state" and pid:
                    nodes = data.get("nodes")
                    if isinstance(nodes, dict):
                        for nid, ninfo in nodes.items():
                            if isinstance(ninfo, dict) and ninfo.get("state") == "running":
                                val = int(ninfo.get("value") or 0)
                                mx = max(1, int(ninfo.get("max") or 1))
                                st = _PROGRESS_STATE.setdefault(pid, {"node": None, "value": 0, "max": 0, "done": False, "error": "", "ts": 0.0})
                                st["node"] = str(nid)
                                st["value"] = val
                                st["max"] = mx
                                st["ts"] = time.time()
                                break
                elif event == "execution_error" and pid:
                    st = _PROGRESS_STATE.setdefault(pid, {"node": None, "value": 0, "max": 0, "done": True, "error": "", "ts": 0.0})
                    st["done"] = True
                    st["error"] = str(data.get("exception_message") or "Execution error")[:220]
                    st["ts"] = time.time()
                    _log_live(f"[ProGen] Ошибка задачи {pid[:8]}: {st['error']}")
                # Keep memory bounded
                if len(_PROGRESS_STATE) > 32:
                    oldest = sorted(_PROGRESS_STATE.items(), key=lambda kv: kv[1].get("ts", 0))[:16]
                    for old_k, _ in oldest:
                        _PROGRESS_STATE.pop(old_k, None)
                        _LAST_LOG_KEY.pop(old_k, None)
        except Exception:
            pass
        return orig_send_sync(event, data, sid)

    srv.send_sync = _wrapped_send_sync
    srv._progen_hooked = True

_install_progress_hook()

@PromptServer.instance.routes.get("/progen/progress")
async def progen_progress(request):
    pid = str(request.rel_url.query.get("prompt_id") or "")
    st = _PROGRESS_STATE.get(pid) if pid else None
    if not st:
        return web.json_response({"ok": True, "found": False})
    return web.json_response({"ok": True, "found": True, **st})

def _safe_unlink(base_dir: str, rel_path: str) -> bool:
    if not rel_path:
        return False
    try:
        base = Path(base_dir).resolve()
        target = (base / rel_path).resolve()
        target.relative_to(base)
        if target.is_file():
            target.unlink()
            return True
    except Exception:
        pass
    return False

@PromptServer.instance.routes.post("/progen/cleanup")
async def progen_cleanup(request):
    try:
        data = await request.json()
    except Exception:
        data = {}
    removed = 0
    if isinstance(data, dict):
        for item in data.get("output_files") or []:
            if not isinstance(item, dict):
                continue
            fname = str(item.get("filename") or "")
            sub = str(item.get("subfolder") or "")
            ftype = str(item.get("type") or "temp")
            rel = f"{sub}/{fname}" if sub else fname
            if ftype == "temp":
                base = folder_paths.get_temp_directory()
            elif ftype == "input":
                base = folder_paths.get_input_directory()
            else:
                base = folder_paths.get_output_directory()
            if _safe_unlink(base, rel):
                removed += 1
        inp_dir = folder_paths.get_input_directory()
        for rel in data.get("input_files") or []:
            if _safe_unlink(inp_dir, str(rel)):
                removed += 1
    return web.json_response({"ok": True, "removed": removed})
"""
    )

# Фоновый вывод живого прогресса генерации прямо в консоль Kaggle/Colab
open("/tmp/progen_live.log", "w").close()
def _bg_live_progress_printer():
    with open("/tmp/progen_live.log", "r", encoding="utf-8", errors="ignore") as f:
        while True:
            line = f.readline()
            if line:
                print(line.rstrip(), flush=True)
            else:
                time.sleep(0.35)

threading.Thread(target=_bg_live_progress_printer, daemon=True).start()

# Фоновая страховка: удаляем забытые временные файлы старше 5 минут (если клиент оборвался)
def _bg_ephemeral_sweeper():
    watch_dirs = (OUTPUT_DIR, TEMP_DIR, f"{WORKDIR}/input")
    while True:
        time.sleep(60)
        cutoff = time.time() - 300
        for d in watch_dirs:
            if not os.path.isdir(d):
                continue
            for root, _, files in os.walk(d):
                for fn in files:
                    fp = os.path.join(root, fn)
                    try:
                        if os.path.getmtime(fp) < cutoff:
                            os.unlink(fp)
                    except OSError:
                        pass

threading.Thread(target=_bg_ephemeral_sweeper, daemon=True).start()

# 3. Установка cloudflared (в /usr/local/bin — не тратит /kaggle/working)
if not os.path.exists("/usr/local/bin/cloudflared"):
    run(
        "wget -q -O /usr/local/bin/cloudflared "
        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && "
        "chmod +x /usr/local/bin/cloudflared"
    )

# 4. Запуск ComfyUI с оптимизацией VRAM/FP16-VAE и выводом в /tmp
subprocess.run(["pkill", "-f", "ComfyUI/main.py"], check=False)
subprocess.run(["pkill", "-f", "cloudflared tunnel"], check=False)
time.sleep(1)

comfy_log = open("/tmp/comfyui.log", "w")
comfy = subprocess.Popen(
    [
        sys.executable,
        f"{WORKDIR}/main.py",
        "--listen", "127.0.0.1",
        "--port", "8188",
        "--normalvram",
        "--fp16-vae",
        "--preview-method", "latent2rgb",
        "--disable-auto-launch",
        "--output-directory", OUTPUT_DIR,
        "--temp-directory", TEMP_DIR,
    ],
    cwd=WORKDIR,
    stdout=comfy_log,
    stderr=subprocess.STDOUT,
)


def dump_comfy_log(lines=40):
    comfy_log.flush()
    if os.path.exists("/tmp/comfyui.log"):
        with open("/tmp/comfyui.log", encoding="utf-8", errors="ignore") as f:
            print("".join(f.readlines()[-lines:]))


print("\nОжидание запуска ComfyUI на 127.0.0.1:8188...")
for _ in range(90):
    if comfy.poll() is not None:
        print(f"ComfyUI завершился с кодом {comfy.returncode}. Последние строки /tmp/comfyui.log:")
        dump_comfy_log(50)
        raise RuntimeError(f"ComfyUI упал при запуске (код {comfy.returncode})")
    try:
        with urllib.request.urlopen("http://127.0.0.1:8188/system_stats", timeout=2) as r:
            if r.status == 200:
                print("ComfyUI запущен!")
                break
    except Exception:
        time.sleep(2)
else:
    print("ComfyUI не успел запуститься. Последние строки /tmp/comfyui.log:")
    dump_comfy_log(50)
    raise RuntimeError("ComfyUI не успел запуститься, проверь /tmp/comfyui.log")

for node_name, label in (
    ("PulidModelLoader", "PuLID"),
    ("ApplyInstantID", "InstantID"),
    ("IPAdapterAdvanced", "IP-Adapter Plus"),
    ("FaceDetailer", "FaceDetailer"),
    ("SAMLoader", "SAM"),
    ("UpscaleModelLoader", "4x Upscaler"),
):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:8188/object_info/{node_name}", timeout=3) as r:
            body = r.read().decode("utf-8", errors="ignore")
            if node_name in body:
                print(f"{label}: OK (готов к работе)")
            else:
                print(f"{label}: НЕ ЗАГРУЗИЛСЯ")
    except Exception as e:
        print(f"Ошибка проверки {label}: {e}")

# 5. Запуск туннеля cloudflared и вывод ссылки для ProGen
tunnel = subprocess.Popen(
    ["cloudflared", "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:8188"],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
)

url_re = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
for line in tunnel.stdout:
    m = url_re.search(line)
    if m:
        print("\n" + "=" * 64)
        print("СКОПИРУЙ ЭТУ ССЫЛКУ В ProGen (раздел «Сервер»):")
        print(m.group(0))
        print("=" * 64 + "\n")
'''


class GenerationCancelled(Exception):
    """Raised when the user cancels an active ComfyUI generation."""


class ComfyError(Exception):
    """Raised when ComfyUI returns an execution or network error."""

    def __init__(self, message: str, *, is_connection_error: bool = False) -> None:
        super().__init__(message)
        self.is_connection_error = is_connection_error


@dataclass
class ServerStatus:
    """Status snapshot returned by ComfyClient.check_server."""

    online: bool
    ping_ms: int | None = None
    queue_size: int = 0
    gpu_name: str = "—"
    vram_gb: float = 0.0
    ram_gb: float = 0.0
    device_type: str = "cuda"
    tiled_vae_available: bool = False
    model_name: str = "SDXL (RealVisXL 5.0)"
    face_engine: str = "PuLID"
    checkpoint_file: str = DEFAULT_CHECKPOINT
    sd15_checkpoint_file: str = ""
    sd15_vae_file: str = ""
    flux_checkpoint_file: str = ""
    flux_nodes_available: bool = False
    vae_file: str = ""
    detail_lora_file: str = ""
    lightning_lora_file: str = ""
    upscaler_file: str = ""
    pulid_file: str = DEFAULT_PULID_FILE
    pulid_available: bool = False
    pulid_supports_mask: bool = False
    ipadapter_available: bool = False
    ipadapter_file: str = ""
    clip_vision_file: str = ""
    ipadapter_defaults: dict[str, Any] = field(default_factory=dict)
    ipadapter_supports_mask: bool = False
    instantid_available: bool = False
    instantid_file: str = ""
    instantid_controlnet_file: str = ""
    instantid_defaults: dict[str, Any] = field(default_factory=dict)
    face_detailer_available: bool = False
    face_detailer_model: str = ""
    hand_detailer_model: str = ""
    face_detailer_defaults: dict[str, Any] = field(default_factory=dict)
    sam_model: str = ""
    pag_available: bool = False
    error: str = ""


def _normalize_url(url: str) -> str:
    cleaned = url.strip().rstrip("/")
    if cleaned and not cleaned.startswith(("http://", "https://")):
        cleaned = f"https://{cleaned}"
    return cleaned


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def _load_font(
    size: int, bold: bool = False
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = FONT_CANDIDATES_BOLD if bold else FONT_CANDIDATES_REGULAR
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


_TLS_PROFILES: tuple[str, ...] = ("x25519", "tls12", "default")
_RETRYABLE_HTTP_STATUSES = frozenset({408, 429, 502, 503, 504})
_POOL_IDLE_TTL = 45.0
_POOL_MAX_PER_HOST = 4


def _build_ssl_context(profile: str) -> ssl.SSLContext:
    """Create an SSLContext with a compact ClientHello to avoid OpenSSL 3.5+ PQ fragmentation."""
    ctx = ssl.create_default_context()
    ctx.options |= getattr(ssl, "OP_IGNORE_UNEXPECTED_EOF", 0)
    if profile == "x25519":
        try:
            ctx.set_ecdh_curve("X25519")
        except (ValueError, ssl.SSLError, AttributeError):
            pass
    elif profile == "tls12":
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.maximum_version = ssl.TLSVersion.TLSv1_2
    return ctx


class _KeepAlivePool:
    """Thread-safe HTTP/1.1 keep-alive connection pool with per-host TLS profile memory."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._conns: dict[tuple[str, str, int], list[tuple[http.client.HTTPConnection, float]]] = {}
        self._preferred_profile: dict[tuple[str, int], str] = {}

    def get_profiles(self, host: str, port: int) -> list[str]:
        with self._lock:
            pref = self._preferred_profile.get((host, port))
        if pref and pref in _TLS_PROFILES:
            return [pref] + [p for p in _TLS_PROFILES if p != pref]
        return list(_TLS_PROFILES)

    def remember_profile(self, host: str, port: int, profile: str) -> None:
        with self._lock:
            self._preferred_profile[(host, port)] = profile

    def checkout(self, key: tuple[str, str, int]) -> http.client.HTTPConnection | None:
        now = time.monotonic()
        with self._lock:
            bucket = self._conns.get(key)
            while bucket:
                conn, ts = bucket.pop()
                if now - ts <= _POOL_IDLE_TTL and conn.sock is not None:
                    return conn
                try:
                    conn.close()
                except Exception:
                    pass
        return None

    def release(self, key: tuple[str, str, int], conn: http.client.HTTPConnection) -> None:
        if conn.sock is None:
            return
        with self._lock:
            bucket = self._conns.setdefault(key, [])
            if len(bucket) >= _POOL_MAX_PER_HOST:
                old_conn, _ = bucket.pop(0)
                try:
                    old_conn.close()
                except Exception:
                    pass
            bucket.append((conn, time.monotonic()))


_HTTP_POOL = _KeepAlivePool()


def _sleep_cancelable(seconds: float, cancel_event: threading.Event | None) -> None:
    if cancel_event is not None:
        if cancel_event.wait(seconds):
            raise GenerationCancelled("Генерация отменена")
    else:
        time.sleep(seconds)


def _curl_request(
    url: str,
    method: str,
    body: bytes | None,
    headers: dict[str, str],
    timeout: float,
) -> tuple[int, bytes]:
    """HTTPS fallback via curl with compact TLS curves / TLS 1.2 and status code capture."""
    attempts = (
        ["--http1.1", "--curves", "X25519:prime256v1:secp384r1"],
        ["--http1.1", "--tlsv1.2", "--tls-max", "1.2"],
    )
    last_err = "connection failed"
    for tls_flags in attempts:
        cmd = [
            "curl",
            "-sS",
            "-L",
            *tls_flags,
            "--retry",
            "2",
            "--retry-all-errors",
            "--retry-delay",
            "1",
            "--connect-timeout",
            str(int(min(max(timeout, 5), 15))),
            "--max-time",
            str(int(max(timeout, 10))),
            "-X",
            method,
            "-w",
            "\n%{http_code}",
        ]
        for k, v in headers.items():
            if k.lower() != "connection":
                cmd.extend(["-H", f"{k}: {v}"])
        if body is not None:
            cmd.extend(["--data-binary", "@-"])
        cmd.append(url)

        res = subprocess.run(
            cmd,
            input=body,
            capture_output=True,
            check=False,
        )
        if res.returncode == 0:
            raw = res.stdout
            sep = raw.rfind(b"\n")
            if sep >= 0:
                code_bytes = raw[sep + 1 :].strip()
                if code_bytes.isdigit():
                    return int(code_bytes), raw[:sep]
            return 200, raw
        err_txt = res.stderr.decode("utf-8", errors="ignore").strip()
        last_err = f"curl ({res.returncode}): {err_txt or 'connection failed'}"
    raise ComfyError(last_err, is_connection_error=True)


def _http_request(
    url: str,
    method: str = "GET",
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 12.0,
    retries: int = 3,
    cancel_event: threading.Event | None = None,
    allow_curl_fallback: bool = True,
    _redirect_depth: int = 0,
) -> tuple[int, bytes]:
    """Perform an HTTP/HTTPS request with keep-alive pooling, TLS profile rotation, and retries."""
    parsed = urllib.parse.urlsplit(url)
    scheme = (parsed.scheme or "https").lower()
    host = parsed.hostname
    if not host:
        raise ComfyError("Некорректный URL сервера", is_connection_error=True)
    port = parsed.port or (443 if scheme == "https" else 80)
    target = parsed.path or "/"
    if parsed.query:
        target = f"{target}?{parsed.query}"

    req_headers: dict[str, str] = {
        "User-Agent": f"ProGen/{APP_VERSION}",
        "Connection": "keep-alive",
        "Accept-Encoding": "identity",
    }
    if headers:
        req_headers.update(headers)
    if body is not None and "Content-Length" not in req_headers:
        req_headers["Content-Length"] = str(len(body))

    pool_key = (scheme, host, port)
    profiles = _HTTP_POOL.get_profiles(host, port) if scheme == "https" else ["plain"]
    last_exc: Exception | None = None
    last_status: int | None = None
    last_body: bytes = b""

    for attempt in range(retries + 1):
        if cancel_event and cancel_event.is_set():
            raise GenerationCancelled("Генерация отменена")

        conn = _HTTP_POOL.checkout(pool_key) if attempt == 0 else None
        reused = conn is not None
        profile = profiles[attempt % len(profiles)]

        for _reuse_try in range(2 if reused else 1):
            if conn is None:
                if scheme == "https":
                    conn = http.client.HTTPSConnection(
                        host,
                        port,
                        timeout=timeout,
                        context=_build_ssl_context(profile),
                    )
                else:
                    conn = http.client.HTTPConnection(host, port, timeout=timeout)
            else:
                conn.timeout = timeout

            try:
                conn.request(method, target, body=body, headers=req_headers)
                resp = conn.getresponse()
                resp_body = resp.read()
                status = resp.status
                location = resp.getheader("Location")
                conn_hdr = (resp.getheader("Connection") or "").lower()

                if resp.will_close or conn_hdr == "close":
                    conn.close()
                else:
                    _HTTP_POOL.release(pool_key, conn)

                if scheme == "https" and not reused:
                    _HTTP_POOL.remember_profile(host, port, profile)

                if status in (301, 302, 303, 307, 308) and location and _redirect_depth < 3:
                    next_url = urllib.parse.urljoin(url, location)
                    next_method = "GET" if status == 303 else method
                    next_body = None if status == 303 else body
                    return _http_request(
                        next_url,
                        method=next_method,
                        body=next_body,
                        headers=headers,
                        timeout=timeout,
                        retries=retries,
                        cancel_event=cancel_event,
                        allow_curl_fallback=allow_curl_fallback,
                        _redirect_depth=_redirect_depth + 1,
                    )

                if status in _RETRYABLE_HTTP_STATUSES and attempt < retries:
                    last_status = status
                    last_body = resp_body
                    break

                return status, resp_body
            except (
                http.client.RemoteDisconnected,
                http.client.BadStatusLine,
                BrokenPipeError,
                ConnectionResetError,
                ssl.SSLEOFError,
            ) as exc:
                try:
                    conn.close()
                except Exception:
                    pass
                conn = None
                if reused:
                    # Pooled keep-alive socket was closed by server; immediately open a fresh one.
                    reused = False
                    continue
                last_exc = exc
                break
            except (
                ssl.SSLError,
                http.client.HTTPException,
                TimeoutError,
                OSError,
            ) as exc:
                try:
                    conn.close()
                except Exception:
                    pass
                conn = None
                last_exc = exc
                break

        if attempt < retries:
            _sleep_cancelable(min(0.35 * (attempt + 1), 1.5), cancel_event)

    if allow_curl_fallback and last_exc is not None and scheme == "https" and shutil.which("curl"):
        return _curl_request(url, method, body, req_headers, timeout)

    if last_status is not None:
        return last_status, last_body
    if last_exc is not None:
        raise ComfyError(str(last_exc), is_connection_error=True) from last_exc
    raise ComfyError("Нет ответа от сервера", is_connection_error=True)


def _parse_comfy_error(raw: bytes, status: int) -> str:
    """Extract a human-readable error message from a ComfyUI HTTP error response."""
    if raw:
        try:
            data = json.loads(raw.decode("utf-8", errors="ignore"))
            if isinstance(data, dict):
                err = data.get("error")
                if isinstance(err, dict):
                    msg = err.get("message") or err.get("details") or str(err)
                elif err:
                    msg = str(err)
                else:
                    msg = ""
                node_errs = data.get("node_errors")
                if isinstance(node_errs, dict) and node_errs:
                    details: list[str] = []
                    for node_info in node_errs.values():
                        if isinstance(node_info, dict):
                            ctype = node_info.get("class_type", "")
                            for e in node_info.get("errors") or []:
                                if isinstance(e, dict):
                                    em = e.get("message") or e.get("details") or ""
                                    if em:
                                        details.append(f"{ctype}: {em}" if ctype else em)
                    if details:
                        return "; ".join(details[:3])
                if msg:
                    return msg
        except json.JSONDecodeError:
            pass
    return f"HTTP {status}"


def _extract_history_error(entry_status: dict[str, Any]) -> str:
    """Extract exception details from ComfyUI /history/<id> status messages."""
    messages = entry_status.get("messages")
    if isinstance(messages, list):
        for item in reversed(messages):
            if isinstance(item, list) and len(item) >= 2 and item[0] == "execution_error":
                info = item[1]
                if isinstance(info, dict):
                    node_type = info.get("node_type") or ""
                    exc_msg = str(info.get("exception_message") or "").strip()
                    if exc_msg:
                        first_line = exc_msg.splitlines()[0][:220]
                        return f"{node_type}: {first_line}" if node_type else first_line
    return "ComfyUI завершил генерацию с ошибкой"


def _http_json(
    url: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 12.0,
    retries: int = 3,
    cancel_event: threading.Event | None = None,
) -> Any:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else None
    status, raw = _http_request(
        url,
        method=method,
        body=data,
        headers=headers,
        timeout=timeout,
        retries=retries,
        cancel_event=cancel_event,
    )
    if status >= 400:
        raise ComfyError(
            _parse_comfy_error(raw, status),
            is_connection_error=(status >= 502),
        )
    if not raw:
        return {}
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ComfyError(
            f"Некорректный JSON от сервера (HTTP {status})",
            is_connection_error=True,
        ) from exc


def _extract_combo_choices(obj_info: Any, node_name: str, input_key: str) -> list[str]:
    """Extract dropdown choices from ComfyUI /object_info/<node> response."""
    if not isinstance(obj_info, dict):
        return []
    node = obj_info.get(node_name)
    if not isinstance(node, dict):
        return []
    required = (node.get("input") or {}).get("required") or {}
    spec = required.get(input_key)
    if isinstance(spec, list) and spec and isinstance(spec[0], list):
        return [str(x) for x in spec[0] if x]
    return []


def _extract_required_defaults(obj_info: Any, node_name: str) -> dict[str, Any]:
    """Extract widget default values from ComfyUI /object_info/<node> required inputs."""
    if not isinstance(obj_info, dict):
        return {}
    node = obj_info.get(node_name)
    if not isinstance(node, dict):
        return {}
    required = (node.get("input") or {}).get("required") or {}
    defaults: dict[str, Any] = {}
    for key, spec in required.items():
        if not isinstance(spec, list) or not spec:
            continue
        first = spec[0]
        meta = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
        if "default" in meta:
            defaults[key] = meta["default"]
        elif isinstance(first, list) and first:
            defaults[key] = first[0]
        elif first == "INT":
            defaults[key] = 0
        elif first == "FLOAT":
            defaults[key] = 0.0
        elif first == "BOOLEAN":
            defaults[key] = False
        elif first == "STRING":
            defaults[key] = ""
    return defaults


def translate_prompt_to_english(
    prompt: str, cancel_event: threading.Event | None = None
) -> str:
    """Translate Russian/Cyrillic prompts to English for SDXL CLIP; fall back safely on errors."""
    text = prompt.strip()
    if not text or not _CYRILLIC_RE.search(text):
        return text

    # 1. Google Translate public endpoint
    try:
        qs = urllib.parse.urlencode(
            {"client": "gtx", "sl": "auto", "tl": "en", "dt": "t", "q": text}
        )
        status, raw = _http_request(
            f"https://translate.googleapis.com/translate_a/single?{qs}",
            method="GET",
            timeout=6.0,
            retries=1,
            cancel_event=cancel_event,
        )
        if status == 200 and raw:
            parsed = json.loads(raw.decode("utf-8"))
            if isinstance(parsed, list) and parsed and isinstance(parsed[0], list):
                parts = [
                    str(seg[0])
                    for seg in parsed[0]
                    if isinstance(seg, list) and seg and seg[0]
                ]
                translated = "".join(parts).strip()
                if translated:
                    return translated
    except GenerationCancelled:
        raise
    except Exception:
        pass

    # 2. Fallback: MyMemory public translation API
    try:
        qs = urllib.parse.urlencode({"q": text[:500], "langpair": "ru|en"})
        status, raw = _http_request(
            f"https://api.mymemory.translated.net/get?{qs}",
            method="GET",
            timeout=6.0,
            retries=0,
            cancel_event=cancel_event,
        )
        if status == 200 and raw:
            parsed = json.loads(raw.decode("utf-8"))
            translated = str(
                (parsed.get("responseData") or {}).get("translatedText") or ""
            ).strip()
            if translated and not _CYRILLIC_RE.search(translated):
                return translated
    except GenerationCancelled:
        raise
    except Exception:
        pass

    return text


_NODE_STAGE_LABELS: dict[str, str] = {
    "1": "Загрузка базовой модели...",
    "8": "Загрузка VAE FP16-Fix...",
    "9": "Применение LoRA...",
    "10": "Загрузка PuLID...",
    "11": "Загрузка EVA-CLIP...",
    "12": "Анализ лица (InsightFace)...",
    "13": "Применение PuLID...",
    "830": "Применение PuLID (персонаж 1)...",
    "831": "Применение PuLID (персонаж 2)...",
    "832": "Применение PuLID (персонаж 3)...",
    "833": "Применение PuLID (персонаж 4)...",
    "14": "Загрузка IP-Adapter...",
    "15": "Загрузка CLIP Vision...",
    "16": "Применение IP-Adapter (персонаж 1)...",
    "18": "Применение IP-Adapter (персонаж 2)...",
    "19": "Применение IP-Adapter (персонаж 3)...",
    "61": "Применение IP-Adapter (персонаж 4)...",
    "17": "Настройка PAG...",
    "55": "Загрузка InstantID...",
    "56": "Анализ геометрии лица (InstantID)...",
    "57": "Загрузка InstantID ControlNet...",
    "58": "Применение InstantID...",
    "60": "Настройка FLUX Guidance...",
    "5": "Генерация изображения",
    "6": "Декодирование изображения (VAE)...",
    "33": "Загрузка 4x апскейлера...",
    "34": "Нейросетевой апскейл 4x...",
    "35": "Подготовка Hires Fix...",
    "36": "Кодирование Hires (VAE)...",
    "37": "Улучшение детализации (Hires Fix)",
    "38": "Декодирование Hires (VAE)...",
    "40": "Поиск лица (YOLO)...",
    "42": "Загрузка SAM...",
    "41": "Проработка лица (FaceDetailer)",
    "920": "Перенос лица #1 (PuLID + FaceDetailer)",
    "921": "Перенос лица #2 (PuLID + FaceDetailer)",
    "922": "Перенос лица #3 (PuLID + FaceDetailer)",
    "923": "Перенос лица #4 (PuLID + FaceDetailer)",
    "50": "Поиск рук (YOLO)...",
    "51": "Проработка рук (HandDetailer)",
    "7": "Сохранение результата...",
}


class _WorkflowProgressTracker:
    """Maps ComfyUI WebSocket node/step events to 0..100% progress and smooth ETA."""

    def __init__(self, workflow: dict[str, Any]) -> None:
        self._node_ranges: dict[str, tuple[float, float]] = {}
        self._current_node: str | None = None
        self._percent: float = 1.0
        self._step: int = 0
        self._max_steps: int = 0
        self._stage: str = "Подготовка задачи..."
        self._t_start: float = time.monotonic()
        self._last_pct: float = 0.0
        self._last_pct_t: float = self._t_start
        self._ema_sec_per_pct: float | None = None
        self._progress_ticks: int = 0

        # Build weighted phase ranges from active nodes in this workflow
        phases: list[tuple[list[str], float]] = []
        prep_nodes = [
            nid
            for nid in ("1", "2", "3", "4", "8", "9", "20", "21", "22", "23", "30", "31", "32",
                        "14", "15", "16", "18", "19", "61",
                        "70", "71", "72", "73", "74", "75", "76", "77", "78", "79",
                        "10", "11", "12", "13", "830", "831", "832", "833",
                        "55", "56", "57", "58", "17", "45", "46", "60")
            if nid in workflow
        ]
        if prep_nodes:
            phases.append((prep_nodes, 6.0))

        if "5" in workflow:
            base_steps = max(1, int(workflow["5"]["inputs"].get("steps", 20)))
            phases.append((["5"], float(base_steps) * 1.4))
        if "6" in workflow:
            phases.append((["6"], 2.5))
        if any(n in workflow for n in ("33", "34", "35", "36")):
            phases.append(([n for n in ("33", "34", "35", "36") if n in workflow], 5.0))
        if "37" in workflow:
            hr_steps = max(1, int(workflow["37"]["inputs"].get("steps", 14)))
            phases.append((["37"], float(hr_steps) * 1.2))
        if "38" in workflow:
            phases.append((["38"], 2.5))
        if "41" in workflow:
            fd_steps = max(1, int(workflow["41"]["inputs"].get("steps", 16)))
            phases.append(([n for n in ("40", "42", "41") if n in workflow], float(fd_steps) * 0.8))
        for pi in range(4):
            pid_fd = f"92{pi}"
            if pid_fd in workflow:
                fd_steps = max(1, int(workflow[pid_fd]["inputs"].get("steps", 18)))
                group = [n for n in ("40", "42", f"90{pi}", f"91{pi}", pid_fd, f"93{pi}") if n in workflow]
                phases.append((group, float(fd_steps) * 0.85))
        if "51" in workflow:
            hd_steps = max(1, int(workflow["51"]["inputs"].get("steps", 16)))
            phases.append(([n for n in ("50", "51") if n in workflow], float(hd_steps) * 0.65))
        if "7" in workflow:
            phases.append((["7"], 2.0))

        total_w = sum(w for _, w in phases) or 1.0
        cursor = 0.0
        for node_ids, w in phases:
            span = (w / total_w) * 99.0
            for idx, nid in enumerate(node_ids):
                # For sampler/detailer nodes give the full phase span; for prep nodes split evenly
                if nid in ("5", "37", "41", "51", "920", "921", "922", "923") or len(node_ids) == 1:
                    self._node_ranges[nid] = (cursor, cursor + span)
                else:
                    sub = span / len(node_ids)
                    self._node_ranges[nid] = (cursor + idx * sub, cursor + (idx + 1) * sub)
            cursor += span

    def _update_eta(self, new_pct: float) -> int | None:
        now = time.monotonic()
        if new_pct > self._last_pct + 0.4:
            dp = new_pct - self._last_pct
            dt = now - self._last_pct_t
            if 0.01 < dt < 120.0:
                inst = dt / dp
                if self._ema_sec_per_pct is None:
                    self._ema_sec_per_pct = inst
                else:
                    self._ema_sec_per_pct = 0.65 * self._ema_sec_per_pct + 0.35 * inst
                self._progress_ticks += 1
            self._last_pct = new_pct
            self._last_pct_t = now

        if self._ema_sec_per_pct is None or new_pct < 3.0:
            return None
        if self._progress_ticks < 2 and (now - self._t_start) < 2.0:
            return None
        rem = max(0.0, 100.0 - new_pct) * self._ema_sec_per_pct
        return max(1, int(round(rem)))

    def on_executing(self, node_id: str | None) -> dict[str, Any]:
        if node_id is None:
            self._percent = 100.0
            self._stage = "Завершение..."
            return {
                "stage": self._stage,
                "percent": 100,
                "eta_seconds": 0,
                "step": self._step,
                "max_steps": self._max_steps,
            }
        self._current_node = str(node_id)
        self._stage = _NODE_STAGE_LABELS.get(self._current_node, "Обработка...")
        if self._current_node in self._node_ranges:
            start_pct, _ = self._node_ranges[self._current_node]
            if start_pct > self._percent:
                self._percent = start_pct
        eta = self._update_eta(self._percent)
        return {
            "stage": self._stage,
            "percent": min(99, max(1, int(round(self._percent)))),
            "eta_seconds": eta,
            "step": self._step,
            "max_steps": self._max_steps,
        }

    def on_progress(
        self, value: int, max_val: int, node_id: str | None = None
    ) -> dict[str, Any]:
        nid = str(node_id) if node_id else self._current_node
        if nid:
            self._current_node = nid
        self._step = max(0, int(value))
        self._max_steps = max(1, int(max_val))
        frac = min(1.0, max(0.0, self._step / self._max_steps))
        if nid and nid in self._node_ranges:
            start_pct, end_pct = self._node_ranges[nid]
            calc = start_pct + frac * (end_pct - start_pct)
        else:
            calc = 5.0 + frac * 90.0
        if calc > self._percent:
            self._percent = calc
        base_lbl = _NODE_STAGE_LABELS.get(nid or "", "Генерация изображения")
        self._stage = f"{base_lbl} ({self._step}/{self._max_steps})"
        eta = self._update_eta(self._percent)
        return {
            "stage": self._stage,
            "percent": min(99, max(1, int(round(self._percent)))),
            "eta_seconds": eta,
            "step": self._step,
            "max_steps": self._max_steps,
        }


def _recv_exact(
    sock: socket.socket,
    n: int,
    stop_event: threading.Event,
    leftover: bytearray | None = None,
    on_idle: Callable[[], None] | None = None,
) -> bytes | None:
    buf = bytearray()
    if leftover:
        take = min(n, len(leftover))
        buf.extend(leftover[:take])
        del leftover[:take]
    while len(buf) < n:
        if stop_event.is_set():
            return None
        try:
            chunk = sock.recv(n - len(buf))
        except socket.timeout:
            if on_idle is not None:
                on_idle()
            continue
        except OSError:
            return None
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _send_ws_frame(sock: socket.socket, opcode: int, payload: bytes) -> None:
    mask = os.urandom(4)
    length = len(payload)
    header = bytearray([0x80 | (opcode & 0x0F)])
    if length < 126:
        header.append(0x80 | length)
    elif length < 65536:
        header.append(0x80 | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(0x80 | 127)
        header.extend(struct.pack("!Q", length))
    header.extend(mask)
    masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
    try:
        sock.sendall(bytes(header) + masked)
    except OSError:
        pass


class _ComfyWSListener:
    """Zero-dependency RFC 6455 WebSocket client for ComfyUI real-time progress & latent2rgb preview."""

    def __init__(
        self,
        base_url: str,
        client_id: str,
        tracker: _WorkflowProgressTracker,
        on_progress: Callable[[dict[str, Any]], None] | None,
        on_preview: Callable[[bytes, str], None] | None,
    ) -> None:
        self._base_url = _normalize_url(base_url)
        self._client_id = client_id
        self._tracker = tracker
        self._on_progress = on_progress
        self._on_preview = on_preview
        self._prompt_id: str | None = None
        self._stop = threading.Event()
        self._done = threading.Event()
        self._error: str | None = None
        self._sock: socket.socket | None = None
        self._leftover = bytearray()
        self._last_event_t: float = 0.0
        self._thread: threading.Thread | None = None

    def set_prompt_id(self, prompt_id: str) -> None:
        self._prompt_id = prompt_id

    @property
    def is_done(self) -> bool:
        return self._done.is_set()

    @property
    def error_message(self) -> str | None:
        return self._error

    @property
    def last_event_time(self) -> float:
        return self._last_event_t

    def start(self) -> bool:
        sock, leftover = self._connect()
        if sock is None:
            return False
        self._sock = sock
        self._leftover = leftover
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()
        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=0.8)

    def _connect(self) -> tuple[socket.socket | None, bytearray]:
        parsed = urllib.parse.urlsplit(self._base_url)
        scheme = (parsed.scheme or "https").lower()
        host = parsed.hostname
        if not host:
            return None, bytearray()
        port = parsed.port or (443 if scheme == "https" else 80)
        base_path = parsed.path.rstrip("/")
        ws_path = f"{base_path}/ws?clientId={urllib.parse.quote(self._client_id)}"
        host_hdr = host if port in (80, 443) else f"{host}:{port}"
        key = base64.b64encode(os.urandom(16)).decode("ascii")

        profiles = _HTTP_POOL.get_profiles(host, port) if scheme == "https" else ["plain"]
        for prof in profiles:
            sock: socket.socket | None = None
            try:
                raw_sock = socket.create_connection((host, port), timeout=6.0)
                if scheme == "https":
                    ctx = _build_ssl_context(prof)
                    sock = ctx.wrap_socket(raw_sock, server_hostname=host)
                else:
                    sock = raw_sock
                req = (
                    f"GET {ws_path} HTTP/1.1\r\n"
                    f"Host: {host_hdr}\r\n"
                    f"Upgrade: websocket\r\n"
                    f"Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Key: {key}\r\n"
                    f"Sec-WebSocket-Version: 13\r\n"
                    f"User-Agent: ProGen/{APP_VERSION}\r\n\r\n"
                ).encode("ascii")
                sock.sendall(req)

                resp_buf = bytearray()
                while b"\r\n\r\n" not in resp_buf and len(resp_buf) < 8192:
                    chunk = sock.recv(1024)
                    if not chunk:
                        break
                    resp_buf.extend(chunk)
                if b"\r\n\r\n" not in resp_buf:
                    sock.close()
                    continue
                head_bytes, trailing = resp_buf.split(b"\r\n\r\n", 1)
                head = head_bytes.decode("latin-1", errors="ignore")
                first_line = head.splitlines()[0] if head else ""
                if " 101 " in first_line:
                    sock.settimeout(0.35)
                    if scheme == "https":
                        _HTTP_POOL.remember_profile(host, port, prof)
                    return sock, bytearray(trailing)
                sock.close()
            except Exception:
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass
        return None, bytearray()

    def _loop(self) -> None:
        reconnects = 0
        while not self._stop.is_set() and not self._done.is_set():
            sock = self._sock
            if sock is None:
                if reconnects >= 3:
                    break
                reconnects += 1
                time.sleep(0.5)
                if self._stop.is_set() or self._done.is_set():
                    break
                new_sock, new_leftover = self._connect()
                if new_sock is None:
                    continue
                self._sock = new_sock
                self._leftover = new_leftover
                sock = new_sock

            frag_opcode = 0
            frag_buf = bytearray()
            last_ping_t = time.monotonic()

            def _maybe_ping() -> None:
                nonlocal last_ping_t
                now = time.monotonic()
                if now - last_ping_t >= 15.0:
                    last_ping_t = now
                    _send_ws_frame(sock, 0x9, b"pg")

            while not self._stop.is_set() and not self._done.is_set():
                hdr = _recv_exact(sock, 2, self._stop, self._leftover, _maybe_ping)
                if not hdr:
                    break
                b0, b1 = hdr[0], hdr[1]
                fin = bool(b0 & 0x80)
                opcode = b0 & 0x0F
                masked = bool(b1 & 0x80)
                length = b1 & 0x7F

                if length == 126:
                    ext = _recv_exact(sock, 2, self._stop, self._leftover)
                    if not ext:
                        break
                    length = struct.unpack("!H", ext)[0]
                elif length == 127:
                    ext = _recv_exact(sock, 8, self._stop, self._leftover)
                    if not ext:
                        break
                    length = struct.unpack("!Q", ext)[0]

                # Guard against malformed huge frames (> 8 MB)
                if length > 8 * 1024 * 1024:
                    break

                mask_key = _recv_exact(sock, 4, self._stop, self._leftover) if masked else None
                if masked and not mask_key:
                    break

                payload = _recv_exact(sock, length, self._stop, self._leftover) if length > 0 else b""
                if payload is None:
                    break
                if mask_key:
                    payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))

                if opcode == 0x8:  # Close
                    break
                if opcode == 0x9:  # Ping -> Pong
                    _send_ws_frame(sock, 0xA, payload[:125])
                    continue
                if opcode == 0xA:  # Pong
                    continue

                if opcode in (0x1, 0x2):
                    if fin:
                        self._handle_message(opcode, payload)
                    else:
                        frag_opcode = opcode
                        frag_buf = bytearray(payload)
                elif opcode == 0x0 and frag_opcode:
                    frag_buf.extend(payload)
                    if fin:
                        self._handle_message(frag_opcode, bytes(frag_buf))
                        frag_opcode = 0
                        frag_buf.clear()

            # Socket closed: close cleanly and allow auto-reconnect if still generating
            try:
                sock.close()
            except OSError:
                pass
            if self._sock is sock:
                self._sock = None
            self._leftover.clear()

    def _handle_message(self, opcode: int, payload: bytes) -> None:
        if opcode == 0x2:
            # ComfyUI binary preview frame: [event_type: uint32][img_format: uint32][image_bytes]
            if self._on_preview and len(payload) > 8:
                ev_type, img_fmt = struct.unpack("!II", payload[:8])
                if ev_type == 1:
                    mime = "image/png" if img_fmt == 2 else "image/jpeg"
                    self._on_preview(payload[8:], mime)
            return

        if opcode != 0x1:
            return
        try:
            msg = json.loads(payload.decode("utf-8", errors="ignore"))
        except json.JSONDecodeError:
            return
        if not isinstance(msg, dict):
            return
        msg_type = msg.get("type")
        data = msg.get("data")
        if not isinstance(data, dict):
            return

        pid = data.get("prompt_id")
        if self._prompt_id and pid and str(pid) != self._prompt_id:
            return

        if msg_type == "executing":
            self._last_event_t = time.monotonic()
            node = data.get("node")
            if node is None:
                node = data.get("display_node")
            info = self._tracker.on_executing(str(node) if node is not None else None)
            if self._on_progress:
                self._on_progress(info)
            if node is None and self._prompt_id and str(pid) == self._prompt_id:
                self._done.set()
        elif msg_type == "progress":
            val = data.get("value")
            mx = data.get("max")
            if isinstance(val, (int, float)) and isinstance(mx, (int, float)) and mx > 0:
                self._last_event_t = time.monotonic()
                info = self._tracker.on_progress(
                    int(val), int(mx), data.get("node")
                )
                if self._on_progress:
                    self._on_progress(info)
        elif msg_type == "progress_state":
            nodes = data.get("nodes")
            if isinstance(nodes, dict):
                for nid, ninfo in nodes.items():
                    if isinstance(ninfo, dict) and ninfo.get("state") == "running":
                        val = ninfo.get("value")
                        mx = ninfo.get("max")
                        if isinstance(val, (int, float)) and isinstance(mx, (int, float)) and mx > 0:
                            self._last_event_t = time.monotonic()
                            info = self._tracker.on_progress(int(val), int(mx), str(nid))
                            if self._on_progress:
                                self._on_progress(info)
                        break
        elif msg_type == "execution_error":
            node_type = data.get("node_type") or ""
            exc_msg = str(data.get("exception_message") or "").strip()
            if exc_msg:
                first_line = exc_msg.splitlines()[0][:220]
                self._error = f"{node_type}: {first_line}" if node_type else first_line
            else:
                self._error = "ComfyUI завершил генерацию с ошибкой"
            self._done.set()


class ComfyClient:
    """Stateless client for ComfyUI HTTP API + local offline preview renderer."""

    @staticmethod
    def check_server(base_url: str, timeout: float = 6.0) -> ServerStatus:
        """Check ComfyUI /system_stats, /queue, and installed checkpoints/PuLID."""
        url = _normalize_url(base_url)
        if not url:
            return ServerStatus(online=False, error="URL туннеля не указан")

        start = time.perf_counter()
        try:
            stats_data = _http_json(f"{url}/system_stats", timeout=timeout, retries=2)
        except (TimeoutError, ValueError, OSError, ComfyError) as exc:
            return ServerStatus(online=False, error=str(exc))

        if not isinstance(stats_data, dict):
            return ServerStatus(online=False, error="Некорректный ответ сервера")

        ping_ms = int((time.perf_counter() - start) * 1000)

        gpu_name = "Неизвестный GPU"
        vram_gb = 0.0
        ram_gb = 0.0
        device_type = "cuda"
        sys_info = stats_data.get("system") or {}
        if isinstance(sys_info, dict):
            ram_total = sys_info.get("ram_total", 0)
            if isinstance(ram_total, (int, float)) and ram_total > 0:
                ram_gb = round(ram_total / (1024**3), 1)
        devices = stats_data.get("devices") or []
        if isinstance(devices, list) and devices and isinstance(devices[0], dict):
            raw_name = str(devices[0].get("name", "GPU"))
            raw_type = str(devices[0].get("type", "cuda")).lower()
            device_type = raw_type or "cuda"
            vram_total = devices[0].get("vram_total", 0)
            if isinstance(vram_total, (int, float)) and vram_total > 0:
                vram_gb = round(vram_total / (1024**3), 1)
            if device_type == "cpu" or "cpu" in raw_name.lower():
                device_type = "cpu"
                gpu_name = f"CPU ({raw_name})" if "cpu" not in raw_name.lower() else raw_name
            else:
                gpu_name = f"{raw_name} ({int(round(vram_gb))} GB)" if vram_gb > 0 else raw_name

        # Reuse the single pooled keep-alive TLS socket instead of opening 6 parallel TLS
        # connections (which triggers SSL EOF / rate-limiting on trycloudflare.com + DPI!).
        queue_size = 0
        try:
            q_data = _http_json(f"{url}/queue", timeout=timeout, retries=1)
            if isinstance(q_data, dict):
                running = q_data.get("queue_running", [])
                pending = q_data.get("queue_pending", [])
                queue_size = (len(running) if isinstance(running, list) else 0) + (
                    len(pending) if isinstance(pending, list) else 0
                )
        except Exception:
            queue_size = 0

        # Fetch all installed nodes in ONE single HTTP request (/object_info) over keep-alive;
        # fall back to sequential single-socket probes only if /object_info fails.
        node_names = {
            "ckpt": "CheckpointLoaderSimple",
            "pulid": "PulidModelLoader",
            "apply_pulid": "ApplyPulid",
            "ipa_loader": "IPAdapterModelLoader",
            "clip_vision": "CLIPVisionLoader",
            "ipa_adv": "IPAdapterAdvanced",
            "det": "UltralyticsDetectorProvider",
            "fd": "FaceDetailer",
            "sam": "SAMLoader",
            "pag": "PerturbedAttentionGuidance",
            "tvae": "VAEDecodeTiled",
            "vae": "VAELoader",
            "flux_g": "FluxGuidance",
            "lora": "LoraLoaderModelOnly",
            "up": "UpscaleModelLoader",
            "iid": "InstantIDModelLoader",
            "cn": "ControlNetLoader",
            "apply_iid": "ApplyInstantID",
            "solid_mask": "SolidMask",
        }
        probes: dict[str, Any] = {}
        full_info: Any = None
        try:
            full_info = _http_json(
                f"{url}/object_info", timeout=max(timeout * 2.5, 16.0), retries=2
            )
        except Exception:
            full_info = None

        if isinstance(full_info, dict) and full_info:
            for key, nname in node_names.items():
                if nname in full_info:
                    probes[key] = {nname: full_info[nname]}
        else:
            for key, nname in node_names.items():
                try:
                    probes[key] = _http_json(
                        f"{url}/object_info/{nname}", timeout=timeout, retries=2
                    )
                except Exception:
                    probes[key] = None

        # Self-healing retry for critical identity/checkpoint nodes if a brief Cloudflare tunnel jitter
        # dropped an individual probe (prevents partial "SDXL with pulid_available=False" zombie status!)
        critical_keys = ("ckpt", "pulid", "apply_pulid", "ipa_loader", "clip_vision", "ipa_adv", "solid_mask", "det", "fd")
        missing_critical = [k for k in critical_keys if not probes.get(k)]
        if missing_critical and full_info is None:
            time.sleep(0.35)
            for key in missing_critical:
                nname = node_names[key]
                try:
                    probes[key] = _http_json(
                        f"{url}/object_info/{nname}", timeout=max(timeout, 8.0), retries=2
                    )
                except Exception:
                    pass

        checkpoint_file = DEFAULT_CHECKPOINT
        sd15_checkpoint_file = ""
        flux_checkpoint_file = ""
        model_name = "SDXL"
        ckpts = _extract_combo_choices(
            probes.get("ckpt"), "CheckpointLoaderSimple", "ckpt_name"
        )
        if ckpts:
            if DEFAULT_SD15_CHECKPOINT in ckpts:
                sd15_checkpoint_file = DEFAULT_SD15_CHECKPOINT
            else:
                sd15_checkpoint_file = next(
                    (c for c in ckpts if "realistic_vision" in c.lower() or "sd15" in c.lower()),
                    "",
                )
            if DEFAULT_FLUX_CHECKPOINT in ckpts:
                flux_checkpoint_file = DEFAULT_FLUX_CHECKPOINT
            else:
                flux_checkpoint_file = next(
                    (c for c in ckpts if "flux" in c.lower()),
                    "",
                )
            if DEFAULT_CHECKPOINT in ckpts:
                checkpoint_file = DEFAULT_CHECKPOINT
            else:
                sdxl_cand = next(
                    (
                        c
                        for c in ckpts
                        if c not in (sd15_checkpoint_file, flux_checkpoint_file)
                    ),
                    "",
                )
                checkpoint_file = sdxl_cand or ckpts[0]
            primary_name = flux_checkpoint_file or checkpoint_file or sd15_checkpoint_file
            model_name = Path(primary_name).stem
            if flux_checkpoint_file and checkpoint_file and flux_checkpoint_file != checkpoint_file:
                model_name = f"FLUX.1 + {Path(checkpoint_file).stem}"

        pulid_available = False
        pulid_file = DEFAULT_PULID_FILE
        pulid_supports_mask = False
        pulids = _extract_combo_choices(
            probes.get("pulid"), "PulidModelLoader", "pulid_file"
        )
        if pulids:
            pulid_available = True
            pulid_file = (
                DEFAULT_PULID_FILE if DEFAULT_PULID_FILE in pulids else pulids[0]
            )
            apply_pulid_info = probes.get("apply_pulid")
            pulid_opt = (
                ((apply_pulid_info.get("ApplyPulid") or {}).get("input") or {}).get("optional") or {}
                if isinstance(apply_pulid_info, dict)
                else {}
            )
            solid_info_p = probes.get("solid_mask")
            pulid_supports_mask = (
                "attn_mask" in pulid_opt
                and isinstance(solid_info_p, dict)
                and "SolidMask" in solid_info_p
            )

        ipadapter_available = False
        ipadapter_file = ""
        clip_vision_file = ""
        ipadapter_defaults: dict[str, Any] = {}
        ipadapter_supports_mask = False
        ipa_files = _extract_combo_choices(
            probes.get("ipa_loader"), "IPAdapterModelLoader", "ipadapter_file"
        )
        clip_files = _extract_combo_choices(
            probes.get("clip_vision"), "CLIPVisionLoader", "clip_name"
        )
        chosen_ipa = (
            DEFAULT_IPADAPTER_FILE
            if DEFAULT_IPADAPTER_FILE in ipa_files
            else next((f for f in ipa_files if "sdxl" in f.lower()), "")
        )
        chosen_clip = (
            DEFAULT_CLIP_VISION_FILE
            if DEFAULT_CLIP_VISION_FILE in clip_files
            else next((f for f in clip_files if "vit-h" in f.lower() or "laion" in f.lower()), clip_files[0] if clip_files else "")
        )
        ipa_adv_info = probes.get("ipa_adv")
        if chosen_ipa and chosen_clip and isinstance(ipa_adv_info, dict) and "IPAdapterAdvanced" in ipa_adv_info:
            ipadapter_available = True
            ipadapter_file = chosen_ipa
            clip_vision_file = chosen_clip
            ipadapter_defaults = _extract_required_defaults(
                ipa_adv_info, "IPAdapterAdvanced"
            )
            ipa_opt = ((ipa_adv_info.get("IPAdapterAdvanced") or {}).get("input") or {}).get("optional") or {}
            solid_info = probes.get("solid_mask")
            ipadapter_supports_mask = (
                "attn_mask" in ipa_opt
                and isinstance(solid_info, dict)
                and "SolidMask" in solid_info
            )

        face_detailer_available = False
        face_detailer_model = ""
        hand_detailer_model = ""
        face_detailer_defaults: dict[str, Any] = {}
        sam_model = ""
        det_models = _extract_combo_choices(
            probes.get("det"), "UltralyticsDetectorProvider", "model_name"
        )
        chosen_det = ""
        if DEFAULT_FACE_BBOX in det_models:
            chosen_det = DEFAULT_FACE_BBOX
        else:
            for m in det_models:
                if "face" in m.lower():
                    chosen_det = m
                    break
        if DEFAULT_HAND_BBOX in det_models:
            hand_detailer_model = DEFAULT_HAND_BBOX
        else:
            for m in det_models:
                if "hand" in m.lower():
                    hand_detailer_model = m
                    break
        fd_info = probes.get("fd")
        if (chosen_det or hand_detailer_model) and isinstance(fd_info, dict) and "FaceDetailer" in fd_info:
            face_detailer_available = bool(chosen_det)
            face_detailer_model = chosen_det
            face_detailer_defaults = _extract_required_defaults(
                fd_info, "FaceDetailer"
            )
            sam_files = _extract_combo_choices(
                probes.get("sam"), "SAMLoader", "model_name"
            )
            if DEFAULT_SAM_MODEL in sam_files:
                sam_model = DEFAULT_SAM_MODEL
            elif sam_files:
                sam_model = sam_files[0]

        pag_info = probes.get("pag")
        pag_available = isinstance(pag_info, dict) and "PerturbedAttentionGuidance" in pag_info

        tvae_info = probes.get("tvae")
        tiled_vae_available = isinstance(tvae_info, dict) and "VAEDecodeTiled" in tvae_info

        vae_file = ""
        sd15_vae_file = ""
        vaes = _extract_combo_choices(probes.get("vae"), "VAELoader", "vae_name")
        if DEFAULT_VAE_FILE in vaes:
            vae_file = DEFAULT_VAE_FILE
        else:
            vae_file = next(
                (v for v in vaes if "sdxl" in v.lower() and "fp16" in v.lower()),
                "",
            )
        if DEFAULT_SD15_VAE in vaes:
            sd15_vae_file = DEFAULT_SD15_VAE
        else:
            sd15_vae_file = next(
                (v for v in vaes if "ft-mse" in v.lower() or "840000" in v.lower()),
                "",
            )

        fg_info = probes.get("flux_g")
        flux_nodes_available = bool(
            flux_checkpoint_file and isinstance(fg_info, dict) and "FluxGuidance" in fg_info
        )

        detail_lora_file = ""
        lightning_lora_file = ""
        loras = _extract_combo_choices(
            probes.get("lora"), "LoraLoaderModelOnly", "lora_name"
        )
        if DEFAULT_DETAIL_LORA in loras:
            detail_lora_file = DEFAULT_DETAIL_LORA
        else:
            detail_lora_file = next(
                (l for l in loras if "detail" in l.lower() and "xl" in l.lower()),
                "",
            )
        if DEFAULT_LIGHTNING_LORA in loras:
            lightning_lora_file = DEFAULT_LIGHTNING_LORA
        else:
            lightning_lora_file = next(
                (l for l in loras if "lightning" in l.lower() and "4step" in l.lower()),
                "",
            )

        upscaler_file = ""
        upscalers = _extract_combo_choices(
            probes.get("up"), "UpscaleModelLoader", "model_name"
        )
        if DEFAULT_UPSCALER_FILE in upscalers:
            upscaler_file = DEFAULT_UPSCALER_FILE
        else:
            upscaler_file = next(
                (u for u in upscalers if "siax" in u.lower() or "ultrasharp" in u.lower()),
                upscalers[0] if upscalers else "",
            )

        instantid_available = False
        instantid_file = ""
        instantid_controlnet_file = ""
        instantid_defaults: dict[str, Any] = {}
        iid_files = _extract_combo_choices(
            probes.get("iid"), "InstantIDModelLoader", "instantid_file"
        )
        cn_files = _extract_combo_choices(
            probes.get("cn"), "ControlNetLoader", "control_net_name"
        )
        chosen_iid = (
            DEFAULT_INSTANTID_FILE
            if DEFAULT_INSTANTID_FILE in iid_files
            else (iid_files[0] if iid_files else "")
        )
        chosen_cn = (
            DEFAULT_INSTANTID_CONTROLNET
            if DEFAULT_INSTANTID_CONTROLNET in cn_files
            else next((c for c in cn_files if "instantid" in c.lower()), "")
        )
        apply_iid_info = probes.get("apply_iid")
        if chosen_iid and chosen_cn and isinstance(apply_iid_info, dict) and "ApplyInstantID" in apply_iid_info:
            instantid_available = True
            instantid_file = chosen_iid
            instantid_controlnet_file = chosen_cn
            instantid_defaults = _extract_required_defaults(
                apply_iid_info, "ApplyInstantID"
            )

        engines: list[str] = []
        if flux_checkpoint_file and flux_nodes_available:
            engines.append("FLUX.1")
        if pulid_available:
            engines.append("PuLID")
        if instantid_available:
            engines.append("InstantID")
        if ipadapter_available:
            engines.append("IP-Adapter")
        if face_detailer_available:
            fd_tag = "Face"
            if hand_detailer_model:
                fd_tag += "+Hand"
            if sam_model:
                fd_tag += "+SAM"
            engines.append(fd_tag)
        if upscaler_file:
            engines.append("4xUpscale")
        if detail_lora_file:
            engines.append("DetailLoRA")
        face_engine = (
            " + ".join(engines)
            if engines
            else ("SD 1.5 (лёгкий)" if sd15_checkpoint_file else "Базовый SDXL")
        )

        return ServerStatus(
            online=True,
            ping_ms=ping_ms,
            queue_size=queue_size,
            gpu_name=gpu_name,
            vram_gb=vram_gb,
            ram_gb=ram_gb,
            device_type=device_type,
            tiled_vae_available=tiled_vae_available,
            model_name=model_name,
            face_engine=face_engine,
            checkpoint_file=checkpoint_file,
            sd15_checkpoint_file=sd15_checkpoint_file,
            sd15_vae_file=sd15_vae_file,
            flux_checkpoint_file=flux_checkpoint_file,
            flux_nodes_available=flux_nodes_available,
            vae_file=vae_file,
            detail_lora_file=detail_lora_file,
            lightning_lora_file=lightning_lora_file,
            upscaler_file=upscaler_file,
            pulid_file=pulid_file,
            pulid_available=pulid_available,
            pulid_supports_mask=pulid_supports_mask,
            ipadapter_available=ipadapter_available,
            ipadapter_file=ipadapter_file,
            clip_vision_file=clip_vision_file,
            ipadapter_defaults=ipadapter_defaults,
            ipadapter_supports_mask=ipadapter_supports_mask,
            instantid_available=instantid_available,
            instantid_file=instantid_file,
            instantid_controlnet_file=instantid_controlnet_file,
            instantid_defaults=instantid_defaults,
            face_detailer_available=face_detailer_available,
            face_detailer_model=face_detailer_model,
            hand_detailer_model=hand_detailer_model,
            face_detailer_defaults=face_detailer_defaults,
            sam_model=sam_model,
            pag_available=pag_available,
        )

    @staticmethod
    def upload_image(
        base_url: str,
        file_path: str,
        timeout: float = 30.0,
        cancel_event: threading.Event | None = None,
    ) -> str:
        """Upload a local reference image to ComfyUI /upload/image via multipart/form-data."""
        url = _normalize_url(base_url)
        src = Path(file_path)
        if not src.exists() or not src.is_file():
            raise ComfyError(f"Файл референса не найден: {src.name}")

        mime, _ = mimetypes.guess_type(str(src))
        mime = mime or "image/png"
        ext = re.sub(r"[^a-zA-Z0-9.]", "", src.suffix.lower()) or ".png"
        boundary = f"----ViNuBoundary{uuid.uuid4().hex}"
        safe_name = f"vinu_{uuid.uuid4().hex[:10]}{ext}"

        try:
            file_bytes = src.read_bytes()
        except OSError as exc:
            raise ComfyError(f"Не удалось прочитать файл референса: {exc}") from exc

        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="image"; filename="{safe_name}"\r\n'
            f"Content-Type: {mime}\r\n\r\n"
        ).encode("utf-8") + file_bytes + (
            f"\r\n--{boundary}\r\n"
            f'Content-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n'
            f"--{boundary}--\r\n"
        ).encode("utf-8")

        try:
            status, raw = _http_request(
                f"{url}/upload/image",
                method="POST",
                body=body,
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                timeout=timeout,
                retries=3,
                cancel_event=cancel_event,
            )
        except ComfyError as exc:
            raise ComfyError(
                f"Ошибка загрузки референса: {exc}",
                is_connection_error=exc.is_connection_error,
            ) from exc

        if status >= 400:
            raise ComfyError(
                f"Ошибка загрузки референса: {_parse_comfy_error(raw, status)}",
                is_connection_error=(status >= 502),
            )
        try:
            data = json.loads(raw.decode("utf-8")) if raw else {}
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ComfyError(
                "Некорректный ответ ComfyUI при загрузке референса",
                is_connection_error=True,
            ) from exc

        uploaded_name = data.get("name") if isinstance(data, dict) else None
        if not uploaded_name:
            raise ComfyError("ComfyUI не вернул имя загруженного файла")
        subfolder = data.get("subfolder")
        return f"{subfolder}/{uploaded_name}" if subfolder else str(uploaded_name)

    @staticmethod
    def build_workflow(
        prompt: str,
        aspect: str,
        quality: str,
        uploaded_refs: list[str],
        checkpoint_file: str = DEFAULT_CHECKPOINT,
        pulid_file: str = DEFAULT_PULID_FILE,
        pulid_supports_mask: bool = False,
        seed: int | None = None,
        size: tuple[int, int] | None = None,
        vae_file: str = "",
        detail_lora_file: str = "",
        lightning_lora_file: str = "",
        upscaler_file: str = "",
        ipadapter_file: str = "",
        clip_vision_file: str = "",
        ipadapter_defaults: dict[str, Any] | None = None,
        ipadapter_supports_mask: bool = False,
        multi_person_refs: bool = False,
        subject_ref_groups: list[list[str]] | None = None,
        subject_prompts: list[str] | None = None,
        instantid_file: str = "",
        instantid_controlnet_file: str = "",
        instantid_defaults: dict[str, Any] | None = None,
        face_detailer_model: str = "",
        hand_detailer_model: str = "",
        face_detailer_defaults: dict[str, Any] | None = None,
        sam_model: str = "",
        pag_available: bool = False,
        edit_source_image: str = "",
        edit_denoise: float = 0.62,
        local_tier: int | None = None,
        vram_gb: float = 16.0,
        device_type: str = "cuda",
        tiled_vae_available: bool = False,
        sd15_checkpoint_file: str = "",
        sd15_vae_file: str = "",
        flux_checkpoint_file: str = "",
        flux_nodes_available: bool = False,
    ) -> dict[str, Any]:
        """Build an optimized ComfyUI API workflow that adapts to installed models (SD1.5/SDXL/FLUX) and any PC hardware."""
        width, height = size if size is not None else ASPECT_SIZES.get(aspect, (832, 1152))
        preset = dict(QUALITY_PRESETS.get(quality, QUALITY_PRESETS["Среднее"]))
        used_seed = seed if seed is not None else random.randint(1, 2**31 - 1)

        # Hardware-adaptive memory & compute strategy (works on CPU-only, 2-6GB, 8-10GB, 12+GB)
        is_cpu = device_type == "cpu" or vram_gb <= 0.0
        is_low_vram = is_cpu or vram_gb <= 6.5
        is_mid_vram = (not is_low_vram) and vram_gb <= 10.5
        insightface_provider = "CPU" if (is_cpu or is_low_vram or is_mid_vram) else "CUDA"
        sam_device_mode = "CPU" if is_low_vram else "AUTO"
        use_tiled_vae = tiled_vae_available and (is_low_vram or is_mid_vram)

        tier = QUALITY_TIERS[clamp_local_tier(local_tier)] if local_tier is not None else None

        def _make_vae_decode(samples_ref: list[Any], v_ref: list[Any], force_tiled: bool = False) -> dict[str, Any]:
            if tiled_vae_available and (use_tiled_vae or force_tiled):
                return {
                    "class_type": "VAEDecodeTiled",
                    "inputs": {"samples": samples_ref, "vae": v_ref, "tile_size": 512, "overlap": 64},
                }
            return {"class_type": "VAEDecode", "inputs": {"samples": samples_ref, "vae": v_ref}}

        def _make_vae_encode(pixels_ref: list[Any], v_ref: list[Any], force_tiled: bool = False) -> dict[str, Any]:
            if tiled_vae_available and (use_tiled_vae or force_tiled):
                return {
                    "class_type": "VAEEncodeTiled",
                    "inputs": {"pixels": pixels_ref, "vae": v_ref, "tile_size": 512, "overlap": 64},
                }
            return {"class_type": "VAEEncode", "inputs": {"pixels": pixels_ref, "vae": v_ref}}

        # --- ENGINE 1: FLUX.1 [dev] FP8 (Tier 5 unrestricted local maximum for text-to-image) ---
        want_flux = (
            bool(flux_checkpoint_file)
            and flux_nodes_available
            and not uploaded_refs
            and (
                (tier is not None and tier.use_flux)
                or (tier is None and not checkpoint_file)
            )
        )
        if want_flux:
            fw, fh = width, height
            if is_cpu and (fw * fh) > (768 * 768):
                ratio = fw / max(fh, 1)
                fw = max(512, min(1024, int(round(math.sqrt(768 * 768 * ratio) / 64.0)) * 64))
                fh = max(512, min(1024, int(round((fw / ratio) / 64.0)) * 64))
            flux_steps = 16 if quality == "Быстро" else (22 if quality == "Среднее" else 28)
            if is_cpu:
                flux_steps = min(flux_steps, 16)

            wf: dict[str, Any] = {
                "1": {
                    "class_type": "CheckpointLoaderSimple",
                    "inputs": {"ckpt_name": flux_checkpoint_file},
                },
                "2": {
                    "class_type": "CLIPTextEncode",
                    "inputs": {"text": prompt, "clip": ["1", 1]},
                },
                "60": {
                    "class_type": "FluxGuidance",
                    "inputs": {"conditioning": ["2", 0], "guidance": 3.5},
                },
                "3": {
                    "class_type": "CLIPTextEncode",
                    "inputs": {"text": "", "clip": ["1", 1]},
                },
                "4": {
                    "class_type": "EmptySD3LatentImage",
                    "inputs": {"width": fw, "height": fh, "batch_size": 1},
                },
            }
            latent_ref_f: list[Any] = ["4", 0]
            base_denoise_f = 1.0
            if edit_source_image:
                wf["45"] = {"class_type": "LoadImage", "inputs": {"image": edit_source_image}}
                wf["46"] = _make_vae_encode(["45", 0], ["1", 2], force_tiled=is_low_vram or is_mid_vram)
                latent_ref_f = ["46", 0]
                base_denoise_f = max(0.35, min(0.85, float(edit_denoise)))

            wf["5"] = {
                "class_type": "KSampler",
                "inputs": {
                    "seed": used_seed,
                    "steps": flux_steps,
                    "cfg": 1.0,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "denoise": base_denoise_f,
                    "model": ["1", 0],
                    "positive": ["60", 0],
                    "negative": ["3", 0],
                    "latent_image": latent_ref_f,
                },
            }
            wf["6"] = _make_vae_decode(["5", 0], ["1", 2], force_tiled=is_low_vram or is_mid_vram)
            out_ref: list[Any] = ["6", 0]

            if upscaler_file and quality == "Макс" and not edit_source_image:
                hr_scale = 1.25 if is_low_vram else 1.4
                tw = max(512, min(2048, int(round((fw * hr_scale) / 64.0)) * 64))
                th = max(512, min(2048, int(round((fh * hr_scale) / 64.0)) * 64))
                wf["33"] = {"class_type": "UpscaleModelLoader", "inputs": {"model_name": upscaler_file}}
                wf["34"] = {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["33", 0], "image": out_ref}}
                wf["35"] = {
                    "class_type": "ImageScale",
                    "inputs": {"image": ["34", 0], "upscale_method": "lanczos", "width": tw, "height": th, "crop": "disabled"},
                }
                out_ref = ["35", 0]

            wf["7"] = {"class_type": "PreviewImage", "inputs": {"images": out_ref}}
            return wf

        # --- ENGINE 2: Lightweight SD 1.5 (Tier 1 ~2.5 GB — works on ANY PC / CPU / 2-4 GB VRAM) ---
        want_sd15 = bool(sd15_checkpoint_file) and (
            (tier is not None and tier.engine == "sd15")
            or (not checkpoint_file or checkpoint_file == sd15_checkpoint_file)
        )
        if want_sd15:
            sw, sh = SD15_ASPECT_SIZES.get(aspect, (512, 704))
            sd15_steps = 18 if quality == "Быстро" else (24 if quality == "Среднее" else 28)
            if is_cpu:
                sd15_steps = min(sd15_steps, 20)
            wf15: dict[str, Any] = {
                "1": {
                    "class_type": "CheckpointLoaderSimple",
                    "inputs": {"ckpt_name": sd15_checkpoint_file},
                },
                "2": {
                    "class_type": "CLIPTextEncode",
                    "inputs": {"text": prompt, "clip": ["1", 1]},
                },
                "3": {
                    "class_type": "CLIPTextEncode",
                    "inputs": {"text": DEFAULT_NEGATIVE_PROMPT, "clip": ["1", 1]},
                },
                "4": {
                    "class_type": "EmptyLatentImage",
                    "inputs": {"width": sw, "height": sh, "batch_size": 1},
                },
            }
            v15_ref: list[Any] = ["1", 2]
            if sd15_vae_file:
                wf15["8"] = {"class_type": "VAELoader", "inputs": {"vae_name": sd15_vae_file}}
                v15_ref = ["8", 0]

            lat15: list[Any] = ["4", 0]
            den15 = 1.0
            if edit_source_image:
                wf15["45"] = {"class_type": "LoadImage", "inputs": {"image": edit_source_image}}
                wf15["46"] = _make_vae_encode(["45", 0], v15_ref)
                lat15 = ["46", 0]
                den15 = max(0.35, min(0.85, float(edit_denoise)))

            wf15["5"] = {
                "class_type": "KSampler",
                "inputs": {
                    "seed": used_seed,
                    "steps": sd15_steps,
                    "cfg": 6.0,
                    "sampler_name": "dpmpp_2m_sde",
                    "scheduler": "karras",
                    "denoise": den15,
                    "model": ["1", 0],
                    "positive": ["2", 0],
                    "negative": ["3", 0],
                    "latent_image": lat15,
                },
            }
            wf15["6"] = _make_vae_decode(["5", 0], v15_ref)
            wf15["7"] = {"class_type": "PreviewImage", "inputs": {"images": ["6", 0]}}
            return wf15

        # --- ENGINE 3: SDXL Photorealism & Identity Stack (Tiers 2..5 & Kaggle 19 GB) ---
        # On CPU-only PCs, gently scale to 768px SDXL bucket (~0.59 MP) so generation completes cleanly
        if is_cpu and (width * height) > (768 * 768):
            ratio = width / max(height, 1)
            target_area = 768 * 768
            width = max(512, min(1024, int(round(math.sqrt(target_area * ratio) / 64.0)) * 64))
            height = max(512, min(1024, int(round((width / ratio) / 64.0)) * 64))

        # Resolve capability gates (capped by local_tier when running in local mode)
        allow_vae = bool(vae_file) and (tier is None or tier.use_vae_fix)
        allow_pulid = bool(pulid_file) and (tier is None or tier.use_pulid)
        allow_ipadapter = (
            bool(ipadapter_file and clip_vision_file)
            and (tier is None or tier.use_ipadapter)
        )
        allow_instantid = (
            bool(instantid_file and instantid_controlnet_file)
            and bool(preset.get("use_instantid"))
            and (tier is None or tier.use_instantid)
        )
        allow_detail_lora = (
            bool(detail_lora_file)
            and bool(preset.get("use_detail_lora"))
            and (tier is None or tier.use_detail_lora)
        )
        allow_hires = bool(preset.get("hires")) and not edit_source_image and (
            tier is None or tier.use_upscaler_hires
        )
        allow_face = bool(preset.get("use_face_detailer") and face_detailer_model) and (
            tier is None or tier.use_face_detailer
        )
        allow_hand = bool(preset.get("use_hand_detailer") and hand_detailer_model) and (
            tier is None or tier.use_hand_detailer
        )
        allow_sam = bool(sam_model) and (tier is None or tier.use_sam)
        allow_pag = bool(pag_available) and float(preset.get("pag_scale", 0.0)) > 0 and (
            tier is None or tier.use_pag
        )

        # Fast Lightning path: used in Local Tier 1 (always) or when quality == "Быстро"
        use_lightning = bool(lightning_lora_file) and (
            (tier is not None and tier.use_lightning_fast)
            or (bool(preset.get("use_lightning")) and not edit_source_image)
        )

        if tier is not None:
            steps = min(int(preset["steps"]), tier.max_steps)
            cfg = min(float(preset["cfg"]), tier.default_cfg)
            detail_steps = min(int(preset.get("detail_steps", 0)), tier.detail_steps)
            detail_lora_strength = min(
                float(preset.get("detail_lora_strength", 0.0)),
                tier.detail_lora_strength,
            )
            # Local Tier 5 on "Макс" unlocks full InstantID; Tier 3+ with "Среднее" also enables neural hires if requested
            if tier.level == 1:
                steps = 6 if use_lightning else 14
                cfg = 2.0 if use_lightning else 4.5
        else:
            steps = int(preset["steps"])
            cfg = float(preset["cfg"])
            detail_steps = int(preset.get("detail_steps", 0))
            detail_lora_strength = float(preset.get("detail_lora_strength", 0.0))

        sampler_name = "dpmpp_2m_sde"
        scheduler_name = "karras"
        if use_lightning:
            steps = 8 if uploaded_refs else 6
            cfg = 2.0
            sampler_name = "dpmpp_sde"
            scheduler_name = "sgm_uniform"
            allow_detail_lora = False
            allow_pag = False
            allow_instantid = False

        workflow: dict[str, Any] = {
            "1": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": checkpoint_file},
            },
            "2": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": prompt, "clip": ["1", 1]},
            },
            "3": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": DEFAULT_NEGATIVE_PROMPT, "clip": ["1", 1]},
            },
            "4": {
                "class_type": "EmptyLatentImage",
                "inputs": {"width": width, "height": height, "batch_size": 1},
            },
        }

        model_ref: list[Any] = ["1", 0]
        pos_ref: list[Any] = ["2", 0]
        neg_ref: list[Any] = ["3", 0]
        vae_ref: list[Any] = ["1", 2]

        if allow_vae:
            workflow["8"] = {
                "class_type": "VAELoader",
                "inputs": {"vae_name": vae_file},
            }
            vae_ref = ["8", 0]

        if use_lightning:
            workflow["9"] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "model": model_ref,
                    "lora_name": lightning_lora_file,
                    "strength_model": 1.0,
                },
            }
            model_ref = ["9", 0]
        elif allow_detail_lora and detail_lora_strength > 0:
            workflow["9"] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "model": model_ref,
                    "lora_name": detail_lora_file,
                    "strength_model": round(detail_lora_strength, 2),
                },
            }
            model_ref = ["9", 0]

        # Preserve clean SDXL+LoRA model ref before IP-Adapter so per-person PuLID stays 100% pure
        base_sdxl_model_ref: list[Any] = list(model_ref)
        load_ids: list[str] = []
        subject_batch_refs: list[list[Any]] = []
        subject_pos_refs: list[list[Any]] = []
        use_per_person_pulid_detailer = False

        if uploaded_refs or subject_ref_groups:
            if multi_person_refs and subject_ref_groups and len(subject_ref_groups) >= 2:
                # Multi-person with 1..3 multi-angle reference photos per subject!
                for s_idx, grp in enumerate(subject_ref_groups[:4]):
                    grp_valid = [g for g in grp[:3] if g]
                    if not grp_valid:
                        continue
                    grp_loads: list[str] = []
                    for r_idx, ref_name in enumerate(grp_valid):
                        nid = f"2{s_idx}{r_idx}"
                        workflow[nid] = {
                            "class_type": "LoadImage",
                            "inputs": {"image": ref_name},
                        }
                        grp_loads.append(nid)
                    batch_ref: list[Any] = [grp_loads[0], 0]
                    for b_idx, next_nid in enumerate(grp_loads[1:]):
                        bid = f"3{s_idx}{b_idx}"
                        workflow[bid] = {
                            "class_type": "ImageBatch",
                            "inputs": {"image1": batch_ref, "image2": [next_nid, 0]},
                        }
                        batch_ref = [bid, 0]
                    load_ids.append(grp_loads[0])
                    subject_batch_refs.append(batch_ref)
                primary_ref = subject_batch_refs[0] if subject_batch_refs else [load_ids[0], 0]
                image_ref = primary_ref
            else:
                for idx, ref_name in enumerate(uploaded_refs[:4]):
                    node_id = str(20 + idx)
                    workflow[node_id] = {
                        "class_type": "LoadImage",
                        "inputs": {"image": ref_name},
                    }
                    load_ids.append(node_id)
                    subject_batch_refs.append([node_id, 0])

                primary_ref = [load_ids[0], 0]
                image_ref = primary_ref
                for idx, next_id in enumerate(load_ids[1:]):
                    batch_id = str(30 + idx)
                    workflow[batch_id] = {
                        "class_type": "ImageBatch",
                        "inputs": {
                            "image1": image_ref,
                            "image2": [next_id, 0],
                        },
                    }
                    image_ref = [batch_id, 0]

            is_multi_people = multi_person_refs and len(subject_batch_refs) >= 2

            if is_multi_people:
                # N distinct people/characters (2..4):
                # 1) Always apply center-framed regional text conditioning (core ComfyUI nodes) so each
                #    person's name/traits stay locked inside their horizontal zone with zero global bleeding
                # 2) When masked IP-Adapter is available, transfer multi-angle hair/outfit/structure per zone
                # 3) Per-subject multi-angle PuLID + FaceDetailer (after Hires) reconstructs each pure face!
                n_subj = min(len(subject_batch_refs), 4)
                margin_frac = 0.06 if n_subj == 2 else 0.03
                usable_frac = 1.0 - 2.0 * margin_frac
                zone_frac = usable_frac / n_subj
                overlap_frac = 0.035 if n_subj == 2 else 0.025
                band_frac = min(usable_frac, zone_frac + overlap_frac * 2)
                band_w = max(64, int(round(width * ((1.0 / n_subj) + overlap_frac * 2))))
                band_w = min(width, band_w)
                feather_px = max(24, int(round(width * (0.07 if n_subj == 2 else 0.05))))

                # Center-framed regional text conditioning (margins prevent subjects from being cut off at edges!)
                subj_texts = list(subject_prompts or [])
                for i in range(n_subj):
                    stxt = (
                        subj_texts[i]
                        if i < len(subj_texts) and subj_texts[i]
                        else prompt
                    )
                    enc_id = f"80{i}"
                    area_id = f"81{i}"
                    comb_id = f"82{i}"
                    x_frac = margin_frac + i * zone_frac - (overlap_frac if i > 0 else 0.0)
                    x_frac = max(0.02, min(1.0 - band_frac - 0.02, x_frac))
                    workflow[enc_id] = {
                        "class_type": "CLIPTextEncode",
                        "inputs": {"text": f"{stxt}, clear unobstructed face looking toward camera, realistic photo, sharp focus", "clip": ["1", 1]},
                    }
                    subject_pos_refs.append([enc_id, 0])
                    workflow[area_id] = {
                        "class_type": "ConditioningSetAreaPercentage",
                        "inputs": {
                            "conditioning": [enc_id, 0],
                            "width": round(band_frac, 3),
                            "height": 0.90,
                            "x": round(x_frac, 3),
                            "y": 0.05,
                            "strength": 1.22,
                        },
                    }
                    workflow[comb_id] = {
                        "class_type": "ConditioningCombine",
                        "inputs": {
                            "conditioning_1": pos_ref,
                            "conditioning_2": [area_id, 0],
                        },
                    }
                    pos_ref = [comb_id, 0]

                use_masked_ipa = bool(allow_ipadapter and ipadapter_supports_mask)
                use_masked_pulid = bool(allow_pulid and pulid_supports_mask)
                used_regional_pulid = use_masked_pulid

                if use_masked_ipa or use_masked_pulid:
                    workflow["70"] = {
                        "class_type": "SolidMask",
                        "inputs": {"value": 0.0, "width": width, "height": height},
                    }
                    workflow["71"] = {
                        "class_type": "SolidMask",
                        "inputs": {"value": 1.0, "width": band_w, "height": height},
                    }
                    for i in range(n_subj):
                        comp_id = str(72 + i * 2)
                        feath_id = str(73 + i * 2)
                        x_pos = 0 if n_subj == 1 else int(round((width - band_w) * (i / (n_subj - 1))))
                        x_pos = max(0, min(width - band_w, x_pos))
                        workflow[comp_id] = {
                            "class_type": "MaskComposite",
                            "inputs": {
                                "destination": ["70", 0],
                                "source": ["71", 0],
                                "x": x_pos,
                                "y": 0,
                                "operation": "add",
                            },
                        }
                        workflow[feath_id] = {
                            "class_type": "FeatherMask",
                            "inputs": {
                                "mask": [comp_id, 0],
                                "left": feather_px if i > 0 else 0,
                                "top": 0,
                                "right": feather_px if i < (n_subj - 1) else 0,
                                "bottom": 0,
                            },
                        }

                if use_masked_ipa:
                    workflow["14"] = {
                        "class_type": "IPAdapterModelLoader",
                        "inputs": {"ipadapter_file": ipadapter_file},
                    }
                    workflow["15"] = {
                        "class_type": "CLIPVisionLoader",
                        "inputs": {"clip_name": clip_vision_file},
                    }
                    ipa_node_ids = ("16", "18", "19", "61")
                    # Pair gently (0.46) when regional PuLID is also active so skin never fries/oversaturates
                    ipa_w = 0.46 if use_masked_pulid else 0.68
                    for i in range(n_subj):
                        feath_id = str(73 + i * 2)
                        ipa_id = ipa_node_ids[i]
                        ipa_in: dict[str, Any] = dict(ipadapter_defaults or {})
                        ipa_in.update(
                            {
                                "model": model_ref,
                                "ipadapter": ["14", 0],
                                "clip_vision": ["15", 0],
                                "image": subject_batch_refs[i],
                                "attn_mask": [feath_id, 0],
                                "weight": ipa_w,
                                "weight_type": "ease in-out",
                                "combine_embeds": "average",
                                "start_at": 0.0,
                                "end_at": 0.72,
                                "embeds_scaling": "K+V",
                            }
                        )
                        workflow[ipa_id] = {
                            "class_type": "IPAdapterAdvanced",
                            "inputs": ipa_in,
                        }
                        model_ref = [ipa_id, 0]

                if use_masked_pulid:
                    # Inject each person's 3-angle PuLID identity directly into the Base KSampler via attn_mask!
                    # Schedule 0.0 -> 0.80 plants exact skull/facial structure while RealVisXL renders natural skin pores in 0.80 -> 1.0
                    workflow["10"] = {
                        "class_type": "PulidModelLoader",
                        "inputs": {"pulid_file": pulid_file},
                    }
                    workflow["11"] = {
                        "class_type": "PulidEvaClipLoader",
                        "inputs": {},
                    }
                    workflow["12"] = {
                        "class_type": "PulidInsightFaceLoader",
                        "inputs": {"provider": insightface_provider},
                    }
                    for i in range(n_subj):
                        feath_id = str(73 + i * 2)
                        rp_id = f"83{i}"
                        workflow[rp_id] = {
                            "class_type": "ApplyPulid",
                            "inputs": {
                                "model": model_ref,
                                "pulid": ["10", 0],
                                "eva_clip": ["11", 0],
                                "face_analysis": ["12", 0],
                                "image": subject_batch_refs[i],
                                "attn_mask": [feath_id, 0],
                                "method": "fidelity",
                                "weight": 0.92,
                                "start_at": 0.0,
                                "end_at": 0.80,
                            },
                        }
                        model_ref = [rp_id, 0]

                use_per_person_pulid_detailer = bool(allow_pulid and allow_face)
            else:
                used_regional_pulid = False
                # Single person (or multiple angles of the same person): full RealVisXL-tuned identity stack
                single_img_ref = primary_ref if multi_person_refs else image_ref

                if allow_ipadapter:
                    workflow["14"] = {
                        "class_type": "IPAdapterModelLoader",
                        "inputs": {"ipadapter_file": ipadapter_file},
                    }
                    workflow["15"] = {
                        "class_type": "CLIPVisionLoader",
                        "inputs": {"clip_name": clip_vision_file},
                    }
                    ipa_inputs: dict[str, Any] = dict(ipadapter_defaults or {})
                    ipa_inputs.update(
                        {
                            "model": model_ref,
                            "ipadapter": ["14", 0],
                            "clip_vision": ["15", 0],
                            "image": single_img_ref,
                            "weight": 0.34 if allow_instantid else 0.38,
                            "weight_type": "ease in-out",
                            "combine_embeds": "average",
                            "start_at": 0.0,
                            "end_at": 0.65,
                            "embeds_scaling": "K+V",
                        }
                    )
                    workflow["16"] = {
                        "class_type": "IPAdapterAdvanced",
                        "inputs": ipa_inputs,
                    }
                    model_ref = ["16", 0]

                if allow_pulid:
                    workflow["10"] = {
                        "class_type": "PulidModelLoader",
                        "inputs": {"pulid_file": pulid_file},
                    }
                    workflow["11"] = {
                        "class_type": "PulidEvaClipLoader",
                        "inputs": {},
                    }
                    workflow["12"] = {
                        "class_type": "PulidInsightFaceLoader",
                        "inputs": {"provider": insightface_provider},
                    }
                    workflow["13"] = {
                        "class_type": "ApplyPulid",
                        "inputs": {
                            "model": model_ref,
                            "pulid": ["10", 0],
                            "eva_clip": ["11", 0],
                            "face_analysis": ["12", 0],
                            "image": single_img_ref,
                            "method": "fidelity",
                            "weight": 0.88 if allow_instantid else 0.94,
                            "start_at": 0.0,
                            "end_at": 0.80,
                        },
                    }
                    model_ref = ["13", 0]

                if allow_instantid:
                    workflow["55"] = {
                        "class_type": "InstantIDModelLoader",
                        "inputs": {"instantid_file": instantid_file},
                    }
                    workflow["56"] = {
                        "class_type": "InstantIDFaceAnalysis",
                        "inputs": {"provider": insightface_provider},
                    }
                    workflow["57"] = {
                        "class_type": "ControlNetLoader",
                        "inputs": {"control_net_name": instantid_controlnet_file},
                    }
                    iid_inputs: dict[str, Any] = dict(instantid_defaults or {})
                    iid_inputs.update(
                        {
                            "instantid": ["55", 0],
                            "insightface": ["56", 0],
                            "control_net": ["57", 0],
                            "image": primary_ref,
                            "model": model_ref,
                            "positive": pos_ref,
                            "negative": neg_ref,
                            "weight": 0.55 if allow_pulid else 0.78,
                            "start_at": 0.0,
                            "end_at": 0.72,
                        }
                    )
                    workflow["58"] = {
                        "class_type": "ApplyInstantID",
                        "inputs": iid_inputs,
                    }
                    model_ref = ["58", 0]
                    pos_ref = ["58", 1]
                    neg_ref = ["58", 2]

        # Keep identity-patched model without PAG for Hires Fix & Detailers (eliminates 50% UNet overhead on high-res passes!)
        pre_pag_model_ref: list[Any] = list(model_ref)
        pag_scale = float(preset.get("pag_scale", 0.0))
        if allow_pag and pag_scale > 0:
            workflow["17"] = {
                "class_type": "PerturbedAttentionGuidance",
                "inputs": {"model": model_ref, "scale": pag_scale},
            }
            model_ref = ["17", 0]

        def _vae_decode_node(samples_ref: list[Any], force_tiled: bool = False) -> dict[str, Any]:
            if tiled_vae_available and (use_tiled_vae or force_tiled):
                return {
                    "class_type": "VAEDecodeTiled",
                    "inputs": {
                        "samples": samples_ref,
                        "vae": vae_ref,
                        "tile_size": 512,
                        "overlap": 64,
                    },
                }
            return {
                "class_type": "VAEDecode",
                "inputs": {"samples": samples_ref, "vae": vae_ref},
            }

        def _vae_encode_node(pixels_ref: list[Any], force_tiled: bool = False) -> dict[str, Any]:
            if tiled_vae_available and (use_tiled_vae or force_tiled):
                return {
                    "class_type": "VAEEncodeTiled",
                    "inputs": {
                        "pixels": pixels_ref,
                        "vae": vae_ref,
                        "tile_size": 512,
                        "overlap": 64,
                    },
                }
            return {
                "class_type": "VAEEncode",
                "inputs": {"pixels": pixels_ref, "vae": vae_ref},
            }

        latent_ref: list[Any] = ["4", 0]
        base_denoise = 1.0
        if edit_source_image:
            workflow["45"] = {
                "class_type": "LoadImage",
                "inputs": {"image": edit_source_image},
            }
            workflow["46"] = _vae_encode_node(["45", 0])
            latent_ref = ["46", 0]
            base_denoise = max(0.35, min(0.85, float(edit_denoise)))

        workflow["5"] = {
            "class_type": "KSampler",
            "inputs": {
                "seed": used_seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": sampler_name,
                "scheduler": scheduler_name,
                "denoise": base_denoise,
                "model": model_ref,
                "positive": pos_ref,
                "negative": neg_ref,
                "latent_image": latent_ref,
            },
        }
        workflow["6"] = _vae_decode_node(["5", 0])

        final_image_ref: list[Any] = ["6", 0]
        cur_w, cur_h = width, height

        if allow_hires:
            hires_factor = 1.20 if is_low_vram else 1.35
            target_w = max(512, min(2048, int(round((width * hires_factor) / 64.0)) * 64))
            target_h = max(512, min(2048, int(round((height * hires_factor) / 64.0)) * 64))
            if upscaler_file:
                workflow["33"] = {
                    "class_type": "UpscaleModelLoader",
                    "inputs": {"model_name": upscaler_file},
                }
                workflow["34"] = {
                    "class_type": "ImageUpscaleWithModel",
                    "inputs": {
                        "upscale_model": ["33", 0],
                        "image": final_image_ref,
                    },
                }
                workflow["35"] = {
                    "class_type": "ImageScale",
                    "inputs": {
                        "image": ["34", 0],
                        "upscale_method": "lanczos",
                        "width": target_w,
                        "height": target_h,
                        "crop": "disabled",
                    },
                }
            else:
                workflow["35"] = {
                    "class_type": "ImageScale",
                    "inputs": {
                        "image": final_image_ref,
                        "upscale_method": "lanczos",
                        "width": target_w,
                        "height": target_h,
                        "crop": "disabled",
                    },
                }
            cur_w, cur_h = target_w, target_h
            workflow["36"] = _vae_encode_node(["35", 0], force_tiled=is_low_vram or is_mid_vram)
            workflow["37"] = {
                "class_type": "KSampler",
                "inputs": {
                    "seed": used_seed + 7,
                    "steps": 14,
                    "cfg": 4.5,
                    "sampler_name": "dpmpp_2m_sde",
                    "scheduler": "karras",
                    "denoise": 0.26,
                    "model": pre_pag_model_ref,
                    "positive": pos_ref,
                    "negative": neg_ref,
                    "latent_image": ["36", 0],
                },
            }
            workflow["38"] = _vae_decode_node(["37", 0], force_tiled=is_low_vram or is_mid_vram)
            final_image_ref = ["38", 0]

        sam_ref: list[Any] | None = None
        if (allow_face or allow_hand) and allow_sam:
            workflow["42"] = {
                "class_type": "SAMLoader",
                "inputs": {"model_name": sam_model, "device_mode": sam_device_mode},
            }
            sam_ref = ["42", 0]

        face_guide_px = 512 if is_low_vram else 768

        def _make_detailer_inputs(
            img_ref: list[Any],
            detector_id: str,
            detail_seed: int,
            denoise_val: float,
            crop_factor: float,
            guide_px: int = face_guide_px,
        ) -> dict[str, Any]:
            fd_in: dict[str, Any] = dict(face_detailer_defaults or {})
            fd_in.update(
                {
                    "image": img_ref,
                    "model": pre_pag_model_ref,
                    "clip": ["1", 1],
                    "vae": vae_ref,
                    "positive": pos_ref,
                    "negative": neg_ref,
                    "bbox_detector": [detector_id, 0],
                    "guide_size": guide_px,
                    "guide_size_for": True,
                    "max_size": 1024,
                    "seed": detail_seed,
                    "steps": detail_steps or 16,
                    "cfg": cfg if not use_lightning else 4.5,
                    "sampler_name": "dpmpp_2m_sde",
                    "scheduler": "karras",
                    "denoise": denoise_val,
                    "feather": 8,
                    "noise_mask": True,
                    "force_inpaint": True,
                    "bbox_threshold": 0.5,
                    "bbox_dilation": 10,
                    "bbox_crop_factor": crop_factor,
                    "sam_detection_hint": "center-1",
                    "sam_dilation": 0,
                    "sam_threshold": 0.93,
                    "sam_bbox_expansion": 0,
                    "sam_mask_hint_threshold": 0.7,
                    "sam_mask_hint_use_negative": "False",
                    "drop_size": 10,
                    "wildcard": "",
                    "cycle": 1,
                }
            )
            if sam_ref is not None:
                fd_in["sam_model_opt"] = sam_ref
            return fd_in

        if use_per_person_pulid_detailer and len(load_ids) >= 2:
            # Per-person PuLID + FaceDetailer (full dilated YOLO face bbox without tight SAM inner-skin clamp):
            # Crop each subject's horizontal zone, reconstruct ONLY that person's complete face/forehead/tattoos
            # with 100% pure multi-angle PuLID identity (weight=1.0, denoise=0.68) and composite seamlessly!
            workflow["40"] = {
                "class_type": "UltralyticsDetectorProvider",
                "inputs": {"model_name": face_detailer_model},
            }
            workflow["10"] = {
                "class_type": "PulidModelLoader",
                "inputs": {"pulid_file": pulid_file},
            }
            workflow["11"] = {
                "class_type": "PulidEvaClipLoader",
                "inputs": {},
            }
            workflow["12"] = {
                "class_type": "PulidInsightFaceLoader",
                "inputs": {"provider": insightface_provider},
            }
            n_subj = min(len(load_ids), 4)
            pad_px = int(round(cur_w * 0.015))
            min_face_px = max(28, int(round(cur_h * 0.035)))
            for i in range(n_subj):
                base_x = int(round(cur_w * i / n_subj))
                base_x2 = int(round(cur_w * (i + 1) / n_subj))
                zx = max(0, base_x - (pad_px if i > 0 else 0))
                zx2 = min(cur_w, base_x2 + (pad_px if i < n_subj - 1 else 0))
                zw = max(64, zx2 - zx)

                crop_id = f"90{i}"
                pulid_id = f"91{i}"
                fd_id = f"92{i}"
                comp_id = f"93{i}"

                workflow[crop_id] = {
                    "class_type": "ImageCrop",
                    "inputs": {
                        "image": final_image_ref,
                        "width": zw,
                        "height": cur_h,
                        "x": zx,
                        "y": 0,
                    },
                }
                # When regional masked PuLID already sculpted each person's true head in Base+Hires,
                # FaceDetailer acts as a native-SDXL (768px) surgical finisher (denoise=0.45, crop=2.2)
                # for razor-sharp likeness, tattoos, eyes & skin pores with zero pasted-on seams!
                det_pulid_w = 0.92 if used_regional_pulid else 0.98
                det_pulid_end = 0.82 if used_regional_pulid else 0.90
                det_denoise = 0.45 if used_regional_pulid else 0.64
                det_crop = 2.2 if used_regional_pulid else 2.5
                det_steps = max(detail_steps or 18, 18 if used_regional_pulid else 22)
                workflow[pulid_id] = {
                    "class_type": "ApplyPulid",
                    "inputs": {
                        "model": base_sdxl_model_ref,
                        "pulid": ["10", 0],
                        "eva_clip": ["11", 0],
                        "face_analysis": ["12", 0],
                        "image": subject_batch_refs[i],
                        "method": "fidelity",
                        "weight": det_pulid_w,
                        "start_at": 0.0,
                        "end_at": det_pulid_end,
                    },
                }
                fd_inputs = _make_detailer_inputs(
                    [crop_id, 0], "40", used_seed + 10 + i, det_denoise, det_crop
                )
                fd_inputs.pop("sam_model_opt", None)
                fd_inputs["model"] = [pulid_id, 0]
                if i < len(subject_pos_refs):
                    fd_inputs["positive"] = subject_pos_refs[i]
                fd_inputs["steps"] = det_steps
                fd_inputs["bbox_threshold"] = 0.35
                fd_inputs["bbox_dilation"] = 18 if used_regional_pulid else 22
                fd_inputs["feather"] = 16 if used_regional_pulid else 20
                fd_inputs["drop_size"] = min_face_px
                workflow[fd_id] = {
                    "class_type": "FaceDetailer",
                    "inputs": fd_inputs,
                }
                workflow[comp_id] = {
                    "class_type": "ImageCompositeMasked",
                    "inputs": {
                        "destination": final_image_ref,
                        "source": [fd_id, 0],
                        "x": zx,
                        "y": 0,
                        "resize_source": False,
                    },
                }
                final_image_ref = [comp_id, 0]
        elif allow_face:
            face_denoise = 0.25 if multi_person_refs else (0.38 if uploaded_refs else 0.38)
            workflow["40"] = {
                "class_type": "UltralyticsDetectorProvider",
                "inputs": {"model_name": face_detailer_model},
            }
            workflow["41"] = {
                "class_type": "FaceDetailer",
                "inputs": _make_detailer_inputs(
                    final_image_ref, "40", used_seed + 1, face_denoise, 2.2
                ),
            }
            final_image_ref = ["41", 0]

        if allow_hand:
            workflow["50"] = {
                "class_type": "UltralyticsDetectorProvider",
                "inputs": {"model_name": hand_detailer_model},
            }
            hd_inputs = _make_detailer_inputs(
                final_image_ref, "50", used_seed + 2, 0.35, 2.0, guide_px=512
            )
            hd_inputs["steps"] = min(detail_steps or 14, 14)
            hd_inputs["bbox_threshold"] = 0.55
            hd_inputs["drop_size"] = 24
            workflow["51"] = {
                "class_type": "FaceDetailer",
                "inputs": hd_inputs,
            }
            final_image_ref = ["51", 0]

        workflow["7"] = {
            "class_type": "PreviewImage",
            "inputs": {"images": final_image_ref},
        }
        return workflow

    @staticmethod
    def interrupt(
        base_url: str, timeout: float = 3.0, prompt_id: str | None = None
    ) -> bool:
        """Stop the active ComfyUI generation and remove any pending item from queue."""
        url = _normalize_url(base_url)
        if not url:
            return False
        ok = False
        if prompt_id:
            try:
                _http_json(
                    f"{url}/queue",
                    method="POST",
                    payload={"delete": [prompt_id]},
                    timeout=timeout,
                    retries=0,
                )
                ok = True
            except Exception:
                pass
        try:
            _http_json(
                f"{url}/interrupt",
                method="POST",
                payload={},
                timeout=timeout,
                retries=0,
            )
            return True
        except Exception:
            return ok

    @staticmethod
    def cleanup_server_files(
        base_url: str,
        prompt_id: str | None = None,
        output_files: list[dict[str, str]] | None = None,
        input_files: list[str] | None = None,
        timeout: float = 5.0,
    ) -> None:
        """Delete generated images, uploaded refs, and prompt history from remote ComfyUI server."""
        url = _normalize_url(base_url)
        if not url:
            return
        if output_files or input_files:
            try:
                _http_json(
                    f"{url}/progen/cleanup",
                    method="POST",
                    payload={
                        "output_files": list(output_files or []),
                        "input_files": list(input_files or []),
                    },
                    timeout=timeout,
                    retries=0,
                )
            except Exception:
                pass
        if prompt_id:
            try:
                _http_json(
                    f"{url}/history",
                    method="POST",
                    payload={"delete": [str(prompt_id)]},
                    timeout=timeout,
                    retries=0,
                )
            except Exception:
                pass

    @staticmethod
    def generate(
        base_url: str,
        prompt: str,
        aspect: str,
        quality: str,
        ref_images: list[str],
        server_status: ServerStatus | None = None,
        cancel_event: threading.Event | None = None,
        on_stage: Callable[[str], None] | None = None,
        on_prompt_id: Callable[[str], None] | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        on_preview: Callable[[bytes, str], None] | None = None,
        on_remote_files: Callable[[dict[str, Any]], None] | None = None,
        on_resolved_people: Callable[[list[str]], None] | None = None,
        on_server_status: Callable[[ServerStatus], None] | None = None,
        base_image_path: str | None = None,
        edit_denoise: float = 0.62,
        poll_timeout: float = 900.0,
        local_tier: int | None = None,
        smart_web_refs: bool = True,
    ) -> Image.Image:
        """Run a full ComfyUI generation with smart internet person lookup, real-time WS+HTTP progress, and preview."""
        url = _normalize_url(base_url)
        if not url:
            raise ComfyError("URL сервера не указан")

        def report(stage: str, percent: int | None = None) -> None:
            if on_stage:
                on_stage(stage)
            if on_progress and percent is not None:
                on_progress({"stage": stage, "percent": percent, "eta_seconds": None})

        def check_cancel() -> None:
            if cancel_event and cancel_event.is_set():
                raise GenerationCancelled("Генерация отменена")

        status = server_status
        # Re-probe server if offline OR if cached status had ANY partial tunnel probe failure
        # (e.g. model_name fell back to "SDXL" or PuLID/FaceDetailer/IP-Adapter vanished over trycloudflare)
        need_reprobe = (
            status is None
            or not status.online
            or status.model_name == "SDXL"
            or (
                local_tier != 1
                and not status.sd15_checkpoint_file
                and (
                    not status.pulid_available
                    or not status.pulid_supports_mask
                    or not status.face_detailer_available
                    or not status.ipadapter_available
                )
            )
        )
        if need_reprobe:
            report("Синхронизация возможностей сервера ComfyUI...", percent=1)
            status = ComfyClient.check_server(url, timeout=8.0)
            if not status.online:
                raise ComfyError(status.error or "Сервер ComfyUI недоступен")
            if on_server_status:
                on_server_status(status)

        valid_refs = [p for p in ref_images if p and Path(p).is_file()]
        auto_people_names: list[str] = []
        auto_people_descs: list[str] = []
        auto_people_roles: list[str] = []
        auto_people_ref_groups: list[list[str]] = []
        multi_person_refs = False
        prompt_for_translation = prompt

        # Smart prompt preprocessing: fix wrong keyboard layout & auto-find up to 4 people/characters
        # with up to 3 multi-angle portrait references per person!
        can_use_identity_nodes = (
            local_tier != 1
            and (status.pulid_available or status.instantid_available or status.ipadapter_available)
        )
        can_auto_search = smart_web_refs and not base_image_path and len(valid_refs) <= 1
        if can_auto_search:
            check_cancel()
            max_web_slots = 4 - len(valid_refs)
            try:
                resolved = resolve_prompt_people(
                    prompt,
                    fetch_refs=(local_tier != 1),
                    max_people=max_web_slots,
                    cancel_event=cancel_event,
                    on_stage=lambda s: report(s, percent=1),
                )
                prompt_for_translation = resolved.cleaned_prompt
                # If people were recognized in prompt but initial server check missed PuLID/IP-Adapter
                # over the tunnel, do one final targeted re-probe before deciding!
                if resolved.people and local_tier != 1 and not can_use_identity_nodes:
                    status = ComfyClient.check_server(url, timeout=10.0)
                    if status.online and on_server_status:
                        on_server_status(status)
                    can_use_identity_nodes = (
                        status.pulid_available or status.instantid_available or status.ipadapter_available
                    )
                if can_use_identity_nodes:
                    for person in resolved.people:
                        p_paths = [
                            p for p in (person.ref_image_paths or ([person.ref_image_path] if person.ref_image_path else []))
                            if p and Path(p).is_file()
                        ]
                        if p_paths:
                            auto_people_ref_groups.append(p_paths[:3])
                            auto_people_names.append(person.canonical_en)
                            auto_people_roles.append(person.role_noun or "person")
                            desc = (
                                f"{person.canonical_en}, {person.description_en}"
                                if person.description_en
                                else person.canonical_en
                            )
                            auto_people_descs.append(desc)
                    if auto_people_names and on_resolved_people:
                        on_resolved_people(auto_people_names)
                elif resolved.people and local_tier is None:
                    raise ComfyError(
                        "Сервер ComfyUI не ответил списком нейросетей переноса лица (PuLID / IP-Adapter) "
                        "через туннель cloudflared. Нажми «Проверить» во вкладке «Сервер» или убедись, "
                        "что скрипт в Kaggle полностью докачал модели."
                    )
            except GenerationCancelled:
                raise
            except ComfyError:
                raise
            except Exception:
                # Never fail generation if internet lookup is unavailable
                prompt_for_translation, _ = fix_keyboard_layout(prompt)
        else:
            prompt_for_translation, _ = fix_keyboard_layout(prompt)

        local_subject_groups: list[list[str]] = []
        if valid_refs and auto_people_ref_groups:
            # Mixed mode: user's attached photo + auto-found people/characters (multi-angle each)
            local_subject_groups = ([valid_refs[:1]] + auto_people_ref_groups)[:4]
            subject_prompts = (["portrait of a person"] + auto_people_descs)[:4]
            multi_person_refs = len(local_subject_groups) >= 2
            effective_refs = [p for grp in local_subject_groups for p in grp]
        elif valid_refs:
            effective_refs = valid_refs[:4]
            subject_prompts = []
        elif len(auto_people_ref_groups) >= 2:
            local_subject_groups = auto_people_ref_groups[:4]
            subject_prompts = auto_people_descs[:4]
            multi_person_refs = True
            effective_refs = [p for grp in local_subject_groups for p in grp]
        elif len(auto_people_ref_groups) == 1:
            # Single auto-found person: feed all 3 multi-angle portraits into PuLID + InstantID + IP-Adapter!
            effective_refs = auto_people_ref_groups[0][:3]
            subject_prompts = auto_people_descs[:1]
        else:
            effective_refs = []
            subject_prompts = []

        uploaded_refs: list[str] = []
        uploaded_subject_groups: list[list[str]] = []
        if effective_refs:
            if valid_refs and local_tier == 1:
                raise ComfyError(
                    "На уровне «Минимум» (1) перенос лица по фото отключён. "
                    "Передвинь ползунок в разделе «Локально» на уровень 2 («Базовый») или выше."
                )
            if valid_refs and not status.pulid_available and not status.instantid_available:
                raise ComfyError(
                    "На сервере ComfyUI не установлен PuLID/InstantID. "
                    "Запусти актуальный скрипт из раздела «Сервер» или «Локально»."
                )
            if auto_people_names:
                report(f"Загрузка ракурсов ({', '.join(auto_people_names)} — {len(effective_refs)} фото)...")
            else:
                report(f"Загрузка референсов ({min(len(effective_refs), 4)})...")
            if local_subject_groups:
                for grp in local_subject_groups:
                    up_grp: list[str] = []
                    for ref_path in grp[:3]:
                        check_cancel()
                        up_name = ComfyClient.upload_image(url, ref_path, cancel_event=cancel_event)
                        up_grp.append(up_name)
                        uploaded_refs.append(up_name)
                    if up_grp:
                        uploaded_subject_groups.append(up_grp)
            else:
                for ref_path in effective_refs[:4]:
                    check_cancel()
                    uploaded_refs.append(
                        ComfyClient.upload_image(url, ref_path, cancel_event=cancel_event)
                    )

        uploaded_base = ""
        if base_image_path and Path(base_image_path).is_file():
            check_cancel()
            report("Загрузка предыдущего фото для доработки...")
            uploaded_base = ComfyClient.upload_image(
                url, base_image_path, cancel_event=cancel_event
            )

        check_cancel()
        if multi_person_refs:
            prompt_for_translation = _rewrite_cameraman_in_frame_ru(prompt_for_translation)
        effective_prompt = prompt_for_translation
        if _CYRILLIC_RE.search(prompt_for_translation):
            report("Перевод промпта на английский...")
            effective_prompt = translate_prompt_to_english(
                prompt_for_translation, cancel_event=cancel_event
            )
        if multi_person_refs:
            subject_labels = (
                ["the person from the reference photo"] + auto_people_names
                if valid_refs and auto_people_names
                else list(auto_people_names)
            )
            subject_roles = (
                ["person"] + auto_people_roles
                if valid_refs and auto_people_roles
                else list(auto_people_roles)
            )
            effective_prompt = _build_multiperson_global_prompt(
                effective_prompt, subject_labels, subject_roles
            )
        effective_prompt = _enhance_prompt_for_sdxl(
            effective_prompt, multi_subject=multi_person_refs
        )

        check_cancel()
        report(
            "Доработка предыдущего фото..." if uploaded_base else "Отправка задачи в ComfyUI..."
        )
        gen_size = resolve_aspect_size(aspect, valid_refs)
        workflow = ComfyClient.build_workflow(
            prompt=effective_prompt,
            aspect=aspect,
            quality=quality,
            uploaded_refs=uploaded_refs,
            checkpoint_file=status.checkpoint_file,
            pulid_file=status.pulid_file if status.pulid_available else "",
            pulid_supports_mask=status.pulid_supports_mask,
            size=gen_size,
            vae_file=status.vae_file,
            detail_lora_file=status.detail_lora_file,
            lightning_lora_file=status.lightning_lora_file,
            upscaler_file=status.upscaler_file,
            ipadapter_file=(
                status.ipadapter_file if status.ipadapter_available else ""
            ),
            clip_vision_file=(
                status.clip_vision_file if status.ipadapter_available else ""
            ),
            ipadapter_defaults=status.ipadapter_defaults,
            ipadapter_supports_mask=status.ipadapter_supports_mask,
            multi_person_refs=multi_person_refs,
            subject_ref_groups=uploaded_subject_groups or None,
            subject_prompts=subject_prompts,
            instantid_file=(
                status.instantid_file if status.instantid_available else ""
            ),
            instantid_controlnet_file=(
                status.instantid_controlnet_file if status.instantid_available else ""
            ),
            instantid_defaults=status.instantid_defaults,
            face_detailer_model=(
                status.face_detailer_model if status.face_detailer_available else ""
            ),
            hand_detailer_model=status.hand_detailer_model,
            face_detailer_defaults=status.face_detailer_defaults,
            sam_model=status.sam_model,
            pag_available=status.pag_available,
            edit_source_image=uploaded_base,
            edit_denoise=edit_denoise,
            local_tier=local_tier,
            vram_gb=status.vram_gb,
            device_type=status.device_type,
            tiled_vae_available=status.tiled_vae_available,
            sd15_checkpoint_file=status.sd15_checkpoint_file,
            sd15_vae_file=status.sd15_vae_file,
            flux_checkpoint_file=status.flux_checkpoint_file,
            flux_nodes_available=status.flux_nodes_available,
        )

        client_id = uuid.uuid4().hex
        tracker = _WorkflowProgressTracker(workflow)
        ws_listener = _ComfyWSListener(
            base_url=url,
            client_id=client_id,
            tracker=tracker,
            on_progress=on_progress,
            on_preview=on_preview,
        )
        ws_connected = ws_listener.start()

        prompt_id: str | None = None
        output_meta: dict[str, str] | None = None
        all_uploaded_inputs: list[str] = list(uploaded_refs) + (
            [uploaded_base] if uploaded_base else []
        )
        succeeded = False
        try:
            try:
                resp = _http_json(
                    f"{url}/prompt",
                    method="POST",
                    payload={"prompt": workflow, "client_id": client_id},
                    timeout=20.0,
                    retries=3,
                    cancel_event=cancel_event,
                )
            except ComfyError as exc:
                raise ComfyError(
                    f"Не удалось отправить задачу: {exc}",
                    is_connection_error=exc.is_connection_error,
                ) from exc

            if isinstance(resp, dict) and (resp.get("error") or resp.get("node_errors")):
                err_msg = _parse_comfy_error(
                    json.dumps(resp, ensure_ascii=False).encode("utf-8"), 400
                )
                raise ComfyError(f"Ошибка ComfyUI: {err_msg}")

            prompt_id = resp.get("prompt_id") if isinstance(resp, dict) else None
            if not prompt_id:
                raise ComfyError("ComfyUI не вернул prompt_id")
            ws_listener.set_prompt_id(str(prompt_id))
            if on_prompt_id:
                on_prompt_id(str(prompt_id))

            stall_timeout = max(poll_timeout, 900.0) if status.device_type == "cpu" else max(360.0, min(poll_timeout, 600.0))
            max_wall_timeout = max(poll_timeout * 2.5, 2400.0)
            report(
                "Доработка предыдущего фото..." if uploaded_base else "Запуск генерации...",
                percent=2,
            )
            t_gen_start = time.monotonic()
            last_activity_t = t_gen_start
            consecutive_poll_errors = 0
            bridge_progress_supported: bool | None = None
            last_bridge_key: tuple[Any, Any, Any] | None = None

            # Activity-aware timeout: NEVER kill an active generation that is still advancing steps!
            while (time.monotonic() - t_gen_start) < max_wall_timeout and (time.monotonic() - last_activity_t) < stall_timeout:
                check_cancel()
                if ws_listener.error_message:
                    raise ComfyError(ws_listener.error_message)

                now = time.monotonic()
                if ws_listener.last_event_time > last_activity_t:
                    last_activity_t = ws_listener.last_event_time

                # Bulletproof HTTP progress fallback if WebSocket is unavailable or quiet (>1.8s)
                ws_quiet = (not ws_connected) or (
                    ws_listener.last_event_time > 0 and (now - ws_listener.last_event_time) > 1.8
                ) or (ws_listener.last_event_time == 0 and (now - t_gen_start) > 2.2)

                if ws_quiet and bridge_progress_supported is not False:
                    try:
                        p_status, p_raw = _http_request(
                            f"{url}/progen/progress?prompt_id={urllib.parse.quote(str(prompt_id))}",
                            method="GET",
                            timeout=3.5,
                            retries=0,
                            cancel_event=cancel_event,
                        )
                        if p_status == 404:
                            bridge_progress_supported = False
                        elif p_status == 200 and p_raw:
                            bridge_progress_supported = True
                            pdata = json.loads(p_raw.decode("utf-8", errors="ignore"))
                            if isinstance(pdata, dict) and pdata.get("found"):
                                if pdata.get("error"):
                                    raise ComfyError(str(pdata["error"]))
                                b_node = pdata.get("node")
                                b_val = int(pdata.get("value") or 0)
                                b_max = int(pdata.get("max") or 0)
                                b_key = (b_node, b_val, b_max)
                                if b_key != last_bridge_key:
                                    last_bridge_key = b_key
                                    last_activity_t = now
                                    if b_max > 0 and b_val > 0:
                                        info = tracker.on_progress(b_val, b_max, b_node)
                                        if on_progress:
                                            on_progress(info)
                                    elif b_node is not None:
                                        info = tracker.on_executing(str(b_node))
                                        if on_progress:
                                            on_progress(info)
                    except GenerationCancelled:
                        raise
                    except ComfyError:
                        raise
                    except Exception:
                        pass
                elif ws_quiet and bridge_progress_supported is False and ws_listener.last_event_time == 0:
                    # Fallback for legacy ComfyUI servers without /progen/progress when WS is blocked
                    elapsed = now - t_gen_start
                    est_total = 45.0 if quality == "Макс" else (24.0 if quality == "Среднее" else 12.0)
                    est_pct = min(90, max(3, int(round((1.0 - math.exp(-elapsed / est_total)) * 92))))
                    if on_progress:
                        on_progress(
                            {
                                "stage": "Генерация на сервере...",
                                "percent": est_pct,
                                "eta_seconds": max(1, int(est_total - elapsed)) if elapsed < est_total else None,
                            }
                        )

                try:
                    hist = _http_json(
                        f"{url}/history/{prompt_id}",
                        timeout=5.0,
                        retries=0,
                        cancel_event=cancel_event,
                    )
                    consecutive_poll_errors = 0
                except GenerationCancelled:
                    raise
                except Exception:
                    consecutive_poll_errors += 1
                    if consecutive_poll_errors >= 15:
                        raise ComfyError(
                            "Потеряна связь с сервером ComfyUI во время генерации",
                            is_connection_error=True,
                        )
                    _sleep_cancelable(0.7, cancel_event)
                    continue

                entry = hist.get(prompt_id) if isinstance(hist, dict) else None
                if isinstance(entry, dict):
                    entry_status = entry.get("status") or {}
                    if entry_status.get("status_str") == "error":
                        raise ComfyError(_extract_history_error(entry_status))
                    outputs = entry.get("outputs") or {}
                    for node_out in outputs.values():
                        if isinstance(node_out, dict) and node_out.get("images"):
                            first_img = node_out["images"][0]
                            if isinstance(first_img, dict) and first_img.get("filename"):
                                output_meta = {
                                    "filename": str(first_img["filename"]),
                                    "subfolder": str(first_img.get("subfolder", "")),
                                    "type": str(first_img.get("type", "output")),
                                }
                                break
                    if output_meta:
                        break
                    if entry_status.get("completed"):
                        raise ComfyError("ComfyUI не вернул изображение")

                # Poll faster when using HTTP progress fallback so progress bar stays smooth
                _sleep_cancelable(1.1 if (ws_connected and not ws_quiet) else 0.75, cancel_event)

            if not output_meta:
                ComfyClient.interrupt(url)
                raise ComfyError("Превышено время ожидания генерации")

            check_cancel()
            report("Скачивание результата...", percent=99)
            qs = urllib.parse.urlencode(output_meta)
            view_url = f"{url}/view?{qs}"
            try:
                status_code, img_bytes = _http_request(
                    view_url,
                    method="GET",
                    timeout=35.0,
                    retries=3,
                    cancel_event=cancel_event,
                )
            except ComfyError as exc:
                raise ComfyError(
                    f"Не удалось скачать результат: {exc}",
                    is_connection_error=exc.is_connection_error,
                ) from exc

            if status_code >= 400 or not img_bytes:
                raise ComfyError(
                    f"Не удалось скачать результат (HTTP {status_code})",
                    is_connection_error=(status_code >= 502),
                )

            try:
                with Image.open(BytesIO(img_bytes)) as opened:
                    result_img = opened.convert("RGB")
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                raise ComfyError(
                    f"Сервер вернул повреждённое изображение: {exc}",
                    is_connection_error=True,
                ) from exc

            succeeded = True
            if on_remote_files:
                on_remote_files(
                    {
                        "base_url": url,
                        "prompt_id": str(prompt_id) if prompt_id else None,
                        "output_files": [output_meta] if output_meta else [],
                        "input_files": all_uploaded_inputs,
                    }
                )
            return result_img
        finally:
            ws_listener.stop()
            if not succeeded and (all_uploaded_inputs or output_meta or prompt_id):
                # On cancel or error, immediately purge temporary/uploaded files from server
                threading.Thread(
                    target=ComfyClient.cleanup_server_files,
                    kwargs={
                        "base_url": url,
                        "prompt_id": str(prompt_id) if prompt_id else None,
                        "output_files": [output_meta] if output_meta else [],
                        "input_files": all_uploaded_inputs,
                    },
                    daemon=True,
                ).start()

    @staticmethod
    def generate_demo_image(
        prompt: str,
        aspect: str,
        quality: str,
        ref_images: list[str],
        accent_hex: str = "#10B981",
        backend_mode: str = "server",
    ) -> Image.Image:
        """Render a clean local preview image when ComfyUI backend is offline."""
        w, h = resolve_aspect_size(aspect, ref_images)
        ar, ag, ab = _hex_to_rgb(accent_hex)

        img = Image.new("RGB", (w, h), (13, 17, 23))
        draw = ImageDraw.Draw(img)

        for y in range(h):
            t = y / max(h - 1, 1)
            r = int(13 + 12 * t + ar * 0.08 * (1 - abs(t - 0.35) * 2))
            g = int(17 + 14 * t + ag * 0.08 * (1 - abs(t - 0.35) * 2))
            b = int(23 + 18 * t + ab * 0.08 * (1 - abs(t - 0.35) * 2))
            draw.line(
                [(0, y), (w, y)],
                fill=(
                    max(0, min(255, r)),
                    max(0, min(255, g)),
                    max(0, min(255, b)),
                ),
            )

        draw.rounded_rectangle(
            [(24, 24), (w - 24, h - 24)],
            radius=24,
            outline=(ar, ag, ab),
            width=2,
        )

        thumb_y = 64
        thumb_x = 56
        drawn_refs = 0
        for ref_path in ref_images:
            if drawn_refs >= 3:
                break
            p = Path(ref_path)
            if p.exists() and p.is_file():
                try:
                    with Image.open(p) as ref:
                        ref_rgb = ref.convert("RGB")
                        ref_rgb.thumbnail((110, 110))
                        pos_x = thumb_x + drawn_refs * 124
                        img.paste(ref_rgb, (pos_x, thumb_y))
                        draw.rectangle(
                            [
                                (pos_x, thumb_y),
                                (
                                    pos_x + ref_rgb.width,
                                    thumb_y + ref_rgb.height,
                                ),
                            ],
                            outline=(ar, ag, ab),
                            width=2,
                        )
                        drawn_refs += 1
                except Exception:
                    pass

        font_title = _load_font(28, bold=True)
        font_meta = _load_font(17, bold=False)
        font_prompt = _load_font(20, bold=False)

        header_y = 204 if drawn_refs > 0 else 72
        draw.text(
            (56, header_y), "ProGen Local Preview", fill=(ar, ag, ab), font=font_title
        )
        draw.text(
            (56, header_y + 42),
            f"Формат: {aspect} ({w}x{h})  |  Качество: {quality}",
            fill=(200, 210, 220),
            font=font_meta,
        )
        draw.text(
            (56, header_y + 72),
            (
                "Локальный ComfyUI не запущен — локальный предпросмотр"
                if backend_mode == "local"
                else "Сервер Kaggle ComfyUI офлайн — локальный предпросмотр"
            ),
            fill=(140, 150, 165),
            font=font_meta,
        )

        snippet = (prompt.strip() or "Без промпта")[:260]
        max_chars = max(28, (w - 112) // 11)
        wrapped_lines: list[str] = []
        for para in snippet.splitlines() or [snippet]:
            wrapped_lines.extend(textwrap.wrap(para, width=max_chars) or [""])
        wrapped_text = "\n".join(wrapped_lines[:8])
        draw.multiline_text(
            (56, header_y + 118),
            f"Промпт:\n{wrapped_text}",
            fill=(240, 246, 252),
            font=font_prompt,
            spacing=8,
        )
        return img
