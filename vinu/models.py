"""Unified model catalog, unrestricted 5-tier local ladder (2.5 GB -> 34.5 GB), and 19 GB Kaggle cap."""

from dataclasses import dataclass
from typing import Any

MAX_KAGGLE_BUDGET_GB = 19.0
MAX_KAGGLE_BUDGET_BYTES = int(MAX_KAGGLE_BUDGET_GB * 1_000_000_000)

MIN_LOCAL_TIER = 1
MAX_LOCAL_TIER = 5
DEFAULT_LOCAL_TIER = 3


@dataclass(frozen=True)
class ModelAsset:
    """Single downloadable model file for local ComfyUI (tiers specifies which levels need it)."""

    id: str
    name: str
    rel_path: str
    url: str
    approx_bytes: int
    tiers: tuple[int, ...]
    role: str
    extract_dir: str | None = None

    @property
    def min_tier(self) -> int:
        return min(self.tiers)


@dataclass(frozen=True)
class QualityTier:
    """One notch on the 5-level local quality/model slider (no 19 GB cap locally)."""

    level: int
    code: str
    engine: str  # "sd15" | "sdxl" | "flux_sdxl"
    title: str
    short_title: str
    vram_hint: str
    description: str
    features: tuple[str, ...]
    custom_nodes: tuple[str, ...]
    # Generation parameter ceilings applied when backend_mode == "local"
    use_lightning_fast: bool
    use_vae_fix: bool
    use_detail_lora: bool
    use_pulid: bool
    use_ipadapter: bool
    use_instantid: bool
    use_upscaler_hires: bool
    use_face_detailer: bool
    use_hand_detailer: bool
    use_sam: bool
    use_pag: bool
    use_flux: bool
    max_steps: int
    default_cfg: float
    detail_steps: int
    detail_lora_strength: float


# Unrestricted local model catalog:
#   Tier 1 (Минимум):  ~2.46 GB  (SD 1.5 Realistic Vision V5.1 + VAE ft-mse — runs on ANY PC / CPU / 2–4 GB VRAM)
#   Tier 2 (Базовый):  ~8.95 GB  (SDXL RealVisXL 5.0 + Lightning + VAE FP16-Fix + PuLID + antelopev2)
#   Tier 3 (Средний):  ~9.68 GB  (+ Add-Detail LoRA + 4x NMKD-Siax + FaceDetailer + SAM ViT-B)
#   Tier 4 (Высокий):  ~17.26 GB (+ IP-Adapter Plus + CLIP ViT-H-14 + HandDetailer + InstantID + ControlNet)
#   Tier 5 (Максимум): ~34.46 GB (+ FLUX.1 [dev] FP8 12B flagship DiT — no 19 GB local limit!)
MODEL_ASSETS: tuple[ModelAsset, ...] = (
    # --- Tier 1 only: Ultra-lightweight SD 1.5 photorealism (~2.46 GB) ---
    ModelAsset(
        id="rv51_sd15",
        name="Realistic Vision V5.1 (SD 1.5)",
        rel_path="models/checkpoints/Realistic_Vision_V5.1_fp16-no-ema.safetensors",
        url="https://huggingface.co/SG161222/Realistic_Vision_V5.1_noVAE/resolve/main/Realistic_Vision_V5.1_fp16-no-ema.safetensors",
        approx_bytes=2_132_625_894,
        tiers=(1,),
        role="Лёгкая фотореалистичная модель — работает даже на CPU и 2–4 ГБ VRAM",
    ),
    ModelAsset(
        id="sd15_vae_mse",
        name="SD 1.5 VAE ft-mse",
        rel_path="models/vae/vae-ft-mse-840000-ema-pruned.safetensors",
        url="https://huggingface.co/stabilityai/sd-vae-ft-mse-original/resolve/main/vae-ft-mse-840000-ema-pruned.safetensors",
        approx_bytes=334_695_179,
        tiers=(1,),
        role="Чёткое декодирование лиц и мелких деталей для SD 1.5",
    ),
    # --- Tiers 2..5: SDXL Photorealism Core ---
    ModelAsset(
        id="realvisxl",
        name="RealVisXL V5.0 (SDXL)",
        rel_path="models/checkpoints/RealVisXL_V5.0_fp16.safetensors",
        url="https://huggingface.co/SG161222/RealVisXL_V5.0/resolve/main/RealVisXL_V5.0_fp16.safetensors",
        approx_bytes=6_938_065_488,
        tiers=(2, 3, 4, 5),
        role="Базовая фотореалистичная модель SDXL 1024px",
    ),
    ModelAsset(
        id="sdxl_lightning_lora",
        name="SDXL Lightning 4-step LoRA",
        rel_path="models/loras/sdxl_lightning_4step_lora.safetensors",
        url="https://huggingface.co/ByteDance/SDXL-Lightning/resolve/main/sdxl_lightning_4step_lora.safetensors",
        approx_bytes=393_800_000,
        tiers=(2, 3, 4, 5),
        role="Ускорение генерации (6–8 шагов) для быстрого режима и слабых ПК",
    ),
    ModelAsset(
        id="sdxl_vae_fix",
        name="SDXL VAE FP16-Fix",
        rel_path="models/vae/sdxl_vae_fp16_fix.safetensors",
        url="https://huggingface.co/madebyollin/sdxl-vae-fp16-fix/resolve/main/sdxl_vae.safetensors",
        approx_bytes=334_712_113,
        tiers=(2, 3, 4, 5),
        role="Чистое декодирование кожи и глаз без FP16-артефактов",
    ),
    ModelAsset(
        id="pulid",
        name="PuLID SDXL (лицо)",
        rel_path="models/pulid/ip-adapter_pulid_sdxl_fp16.safetensors",
        url="https://huggingface.co/huchenlei/ipadapter_pulid/resolve/main/ip-adapter_pulid_sdxl_fp16.safetensors",
        approx_bytes=920_000_000,
        tiers=(2, 3, 4, 5),
        role="Точный перенос черт лица с фото-референсов",
    ),
    ModelAsset(
        id="antelopev2",
        name="InsightFace antelopev2",
        rel_path="models/insightface/models/antelopev2.zip",
        url="https://huggingface.co/MonsterMMORPG/tools/resolve/main/antelopev2.zip",
        approx_bytes=360_000_000,
        tiers=(2, 3, 4, 5),
        role="Анализ геометрии лица (для PuLID и InstantID)",
        extract_dir="models/insightface/models/antelopev2",
    ),
    # --- Tiers 3..5: Detail & Neural Upscale Stack ---
    ModelAsset(
        id="detail_lora",
        name="Add-Detail XL LoRA",
        rel_path="models/loras/add-detail-xl.safetensors",
        url="https://huggingface.co/LyliaEngine/add-detail-xl/resolve/main/add-detail-xl.safetensors",
        approx_bytes=228_000_000,
        tiers=(3, 4, 5),
        role="Микродетализация кожи, волос, ткани и света",
    ),
    ModelAsset(
        id="upscaler_siax",
        name="4x NMKD-Siax 200k (апскейлер)",
        rel_path="models/upscale_models/4x_NMKD-Siax_200k.pth",
        url="https://huggingface.co/GraydientPlatformAPI/safetensor-upscalers/resolve/main/4x_NMKD-Siax_200k.pth",
        approx_bytes=67_000_000,
        tiers=(3, 4, 5),
        role="Нейросетевой 4x-апскейлер для Hires Fix без мыла",
    ),
    ModelAsset(
        id="face_yolo",
        name="FaceDetailer YOLO",
        rel_path="models/ultralytics/bbox/face_yolov8m.pt",
        url="https://huggingface.co/Bingsu/adetailer/resolve/main/face_yolov8m.pt",
        approx_bytes=52_000_000,
        tiers=(3, 4, 5),
        role="Автодетекция и доработка лица в высоком разрешении",
    ),
    ModelAsset(
        id="sam_vit_b",
        name="SAM ViT-B (точные маски)",
        rel_path="models/sams/sam_vit_b_01ec64.pth",
        url="https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
        approx_bytes=375_000_000,
        tiers=(3, 4, 5),
        role="Попиксельная сегментация лиц и рук без швов",
    ),
    # --- Tiers 4..5: Full SDXL Ultra Identity + Outfit Stack ---
    ModelAsset(
        id="ipadapter",
        name="IP-Adapter Plus SDXL (образ/тело)",
        rel_path="models/ipadapter/ip-adapter-plus_sdxl_vit-h.safetensors",
        url="https://huggingface.co/h94/IP-Adapter/resolve/main/sdxl_models/ip-adapter-plus_sdxl_vit-h.safetensors",
        approx_bytes=848_000_000,
        tiers=(4, 5),
        role="Перенос одежды, телосложения и атмосферы с референса",
    ),
    ModelAsset(
        id="clip_vision",
        name="CLIP ViT-H-14 (энкодер референса)",
        rel_path="models/clip_vision/CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors",
        url="https://huggingface.co/h94/IP-Adapter/resolve/main/models/image_encoder/model.safetensors",
        approx_bytes=2_530_000_000,
        tiers=(4, 5),
        role="Визуальный энкодер высокого разрешения для IP-Adapter Plus",
    ),
    ModelAsset(
        id="hand_yolo",
        name="HandDetailer YOLO",
        rel_path="models/ultralytics/bbox/hand_yolov8s.pt",
        url="https://huggingface.co/Bingsu/adetailer/resolve/main/hand_yolov8s.pt",
        approx_bytes=22_600_000,
        tiers=(4, 5),
        role="Автодетекция и исправление кистей и пальцев",
    ),
    ModelAsset(
        id="instantid_adapter",
        name="InstantID Adapter (SDXL)",
        rel_path="models/instantid/ip-adapter.bin",
        url="https://huggingface.co/InstantX/InstantID/resolve/main/ip-adapter.bin",
        approx_bytes=1_690_000_000,
        tiers=(4, 5),
        role="Двойная фиксация идентичности лица в связке с PuLID",
    ),
    ModelAsset(
        id="instantid_controlnet",
        name="InstantID ControlNet (SDXL)",
        rel_path="models/controlnet/instantid_controlnet_sdxl.safetensors",
        url="https://huggingface.co/InstantX/InstantID/resolve/main/ControlNetModel/diffusion_pytorch_model.safetensors",
        approx_bytes=2_500_000_000,
        tiers=(4, 5),
        role="Пространственный ControlNet геометрии лица для максимального сходства",
    ),
    # --- Tier 5 only: Unrestricted Local Flagship (FLUX.1 [dev] FP8 12B) ---
    ModelAsset(
        id="flux1_dev_fp8",
        name="FLUX.1 [dev] FP8 (12B флагман)",
        rel_path="models/checkpoints/flux1-dev-fp8.safetensors",
        url="https://huggingface.co/Comfy-Org/Flux-1-Dev/resolve/main/flux1-dev-fp8.safetensors",
        approx_bytes=17_200_000_000,
        tiers=(5,),
        role="Флагманская модель 12B (текст, руки, фотореализм высшего уровня, без лимита 19 ГБ)",
    ),
)

QUALITY_TIERS: dict[int, QualityTier] = {
    1: QualityTier(
        level=1,
        code="min",
        engine="sd15",
        title="Минимум",
        short_title="Мин.",
        vram_hint="Любой ПК (CPU / 2–4 GB VRAM)",
        description="Минимальный вес (~2.5 ГБ): Realistic Vision V5.1 (SD 1.5) + VAE ft-mse. Потянет даже старый ноутбук без видеокарты.",
        features=("Realistic Vision 5.1", "VAE ft-mse", "0 лишних нод", "CPU / 2+ GB VRAM"),
        custom_nodes=(),
        use_lightning_fast=False,
        use_vae_fix=True,
        use_detail_lora=False,
        use_pulid=False,
        use_ipadapter=False,
        use_instantid=False,
        use_upscaler_hires=False,
        use_face_detailer=False,
        use_hand_detailer=False,
        use_sam=False,
        use_pag=False,
        use_flux=False,
        max_steps=24,
        default_cfg=6.0,
        detail_steps=0,
        detail_lora_strength=0.0,
    ),
    2: QualityTier(
        level=2,
        code="basic",
        engine="sdxl",
        title="Базовый",
        short_title="Баз.",
        vram_hint="CPU / от 4–6 GB VRAM",
        description="Переход на HD SDXL: RealVisXL 5.0 + Lightning (быстрый режим) + VAE FP16-Fix + перенос лица по фото через PuLID.",
        features=("RealVisXL 5.0", "Lightning LoRA", "VAE FP16-Fix", "PuLID (лицо)"),
        custom_nodes=("ComfyUI_PuLID",),
        use_lightning_fast=False,
        use_vae_fix=True,
        use_detail_lora=False,
        use_pulid=True,
        use_ipadapter=False,
        use_instantid=False,
        use_upscaler_hires=False,
        use_face_detailer=False,
        use_hand_detailer=False,
        use_sam=False,
        use_pag=True,
        use_flux=False,
        max_steps=24,
        default_cfg=4.6,
        detail_steps=0,
        detail_lora_strength=0.0,
    ),
    3: QualityTier(
        level=3,
        code="medium",
        engine="sdxl",
        title="Средний",
        short_title="Сред.",
        vram_hint="от 6–8 GB VRAM (или CPU)",
        description="Оптимальный баланс: Add-Detail LoRA, нейросетевой апскейлер 4x NMKD-Siax, FaceDetailer с масками SAM и PAG.",
        features=("RealVisXL 5.0", "PuLID", "Detail LoRA", "4x NMKD-Siax", "FaceDetailer + SAM"),
        custom_nodes=("ComfyUI_PuLID", "ComfyUI-Impact-Pack", "ComfyUI-Impact-Subpack"),
        use_lightning_fast=False,
        use_vae_fix=True,
        use_detail_lora=True,
        use_pulid=True,
        use_ipadapter=False,
        use_instantid=False,
        use_upscaler_hires=True,
        use_face_detailer=True,
        use_hand_detailer=False,
        use_sam=True,
        use_pag=True,
        use_flux=False,
        max_steps=28,
        default_cfg=4.8,
        detail_steps=16,
        detail_lora_strength=0.48,
    ),
    4: QualityTier(
        level=4,
        code="high",
        engine="sdxl",
        title="Высокий",
        short_title="Выс.",
        vram_hint="от 8–12 GB VRAM (авто-тайлинг)",
        description="Почти максимальный (уровень сервера Kaggle 19 ГБ): двойная фиксация лица PuLID + InstantID, IP-Adapter Plus, 4x Hires Fix, Face & Hand + SAM.",
        features=("PuLID + InstantID", "IP-Adapter Plus", "Detail LoRA", "4x Hires Fix", "Face + Hand + SAM"),
        custom_nodes=(
            "ComfyUI_PuLID",
            "ComfyUI_IPAdapter_plus",
            "ComfyUI_InstantID",
            "ComfyUI-Impact-Pack",
            "ComfyUI-Impact-Subpack",
        ),
        use_lightning_fast=False,
        use_vae_fix=True,
        use_detail_lora=True,
        use_pulid=True,
        use_ipadapter=True,
        use_instantid=True,
        use_upscaler_hires=True,
        use_face_detailer=True,
        use_hand_detailer=True,
        use_sam=True,
        use_pag=True,
        use_flux=False,
        max_steps=34,
        default_cfg=5.0,
        detail_steps=20,
        detail_lora_strength=0.55,
    ),
    5: QualityTier(
        level=5,
        code="max",
        engine="flux_sdxl",
        title="Максимум",
        short_title="Макс.",
        vram_hint="от 8–16+ GB VRAM (авто-выгрузка)",
        description="Абсолютный максимум без лимита 19 ГБ (~34.5 ГБ): флагман FLUX.1 [dev] 12B для генерации по промпту + полный стек PuLID + InstantID + IP-Adapter для фото-референсов.",
        features=(
            "FLUX.1 [dev] 12B",
            "PuLID + InstantID",
            "IP-Adapter Plus",
            "Detail LoRA",
            "4x NMKD-Siax Hires",
            "Face + Hand + SAM",
        ),
        custom_nodes=(
            "ComfyUI_PuLID",
            "ComfyUI_IPAdapter_plus",
            "ComfyUI_InstantID",
            "ComfyUI-Impact-Pack",
            "ComfyUI-Impact-Subpack",
        ),
        use_lightning_fast=False,
        use_vae_fix=True,
        use_detail_lora=True,
        use_pulid=True,
        use_ipadapter=True,
        use_instantid=True,
        use_upscaler_hires=True,
        use_face_detailer=True,
        use_hand_detailer=True,
        use_sam=True,
        use_pag=True,
        use_flux=True,
        max_steps=36,
        default_cfg=5.0,
        detail_steps=22,
        detail_lora_strength=0.58,
    ),
}


def clamp_local_tier(value: Any) -> int:
    """Coerce any tier input into a valid integer in [1, 5]."""
    try:
        iv = int(value)
    except (TypeError, ValueError):
        return DEFAULT_LOCAL_TIER
    return max(MIN_LOCAL_TIER, min(MAX_LOCAL_TIER, iv))


def assets_for_tier(tier: int) -> tuple[ModelAsset, ...]:
    """Return all model assets required for the given tier (1..5)."""
    level = clamp_local_tier(tier)
    return tuple(a for a in MODEL_ASSETS if level in a.tiers)


def extra_assets_above_tier(tier: int) -> tuple[ModelAsset, ...]:
    """Return all catalog assets NOT needed by the given tier (eligible for one-click cleanup)."""
    level = clamp_local_tier(tier)
    return tuple(a for a in MODEL_ASSETS if level not in a.tiers)


def tier_approx_bytes(tier: int) -> int:
    """Return total approximate download bytes for the given tier."""
    return sum(a.approx_bytes for a in assets_for_tier(tier))


def serialize_tiers() -> list[dict[str, Any]]:
    """Return JSON-serializable metadata for all 5 quality tiers."""
    result: list[dict[str, Any]] = []
    for level in range(MIN_LOCAL_TIER, MAX_LOCAL_TIER + 1):
        t = QUALITY_TIERS[level]
        t_assets = assets_for_tier(level)
        result.append(
            {
                "level": t.level,
                "code": t.code,
                "engine": t.engine,
                "title": t.title,
                "short_title": t.short_title,
                "vram_hint": t.vram_hint,
                "description": t.description,
                "features": list(t.features),
                "approx_bytes": sum(a.approx_bytes for a in t_assets),
                "file_count": len(t_assets),
            }
        )
    return result
