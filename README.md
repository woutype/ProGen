# ProGen (Generation Pro)

Кроссплатформенное десктопное приложение (Windows и Linux) для генерации и редактирования изображений через **ComfyUI** — локально на своём ПК или на облачном **Kaggle GPU** (оптимизированный стек ≤ 19 ГБ).

## Возможности
- **Облако (Kaggle GPU ≤ 19 ГБ):** готовый скрипт с `RealVisXL V5.0`, `VAE FP16-Fix`, `Add-Detail LoRA`, `SDXL Lightning`, `PuLID`, `InstantID + ControlNet`, `IP-Adapter Plus`, `4x NMKD-Siax`, `Face & Hand Detailer + SAM`, кэшами в `/tmp` и туннелем `cloudflared`.
- **Локально (без лимита 19 ГБ, 5 уровней качества):**
  1. **Минимум (~2.5 ГБ):** SD 1.5 (`Realistic Vision V5.1` + `VAE ft-mse`) — работает даже на CPU и 2–4 ГБ VRAM.
  2. **Базовый (~9.0 ГБ):** SDXL (`RealVisXL 5.0` + `Lightning` + `VAE FP16-Fix` + `PuLID`).
  3. **Средний (~9.7 ГБ):** + `Add-Detail LoRA` + `4x NMKD-Siax` + `FaceDetailer` + `SAM`.
  4. **Высокий (~17.3 ГБ):** + `IP-Adapter Plus` + `CLIP ViT-H` + `HandDetailer` + `InstantID + ControlNet`.
  5. **Максимум (~34.5 ГБ):** + `FLUX.1 [dev] FP8 (12B)` + полный стек SDXL Ultra для фото-референсов.
- **Выбор папки моделей:** при скачивании можно указать любой путь — модели скачиваются туда и автоматически подтягиваются без повторной загрузки, если файлы уже есть на диске.
- **Живой процесс генерации:** WebSocket-прогресс 0–100%, расчёт оставшегося времени (ETA) и лёгкое превью `latent2rgb`.
- **Кроссплатформенность:** нативное окно `GTK3 + WebKit2` на Linux и `WebView2` на Windows, автоподбор флагов памяти под любую видеокарту/CPU.

## Запуск из исходников

### Linux
```bash
pip install -r requirements.txt
./start_vinu.sh
```

### Windows
```bat
pip install -r requirements-windows.txt
Start_ViNu.bat
```

## Автосборка (GitHub Actions)
При каждом пуше в `main`/`master` или создании тега `v*` автоматически собираются 4 артефакта:
- `ProGen-Portable-Windows-x64.zip` — портативная версия для Windows (хранит `data/` и `results/` рядом с `ProGen.exe`).
- `ProGen-Setup-Windows-x64.exe` — установщик Windows (Inno Setup).
- `ProGen-Portable-Linux-x64.tar.gz` — портативная версия для Linux.
- `ProGen-Installer-Linux-x64.deb` — установочный пакет `.deb` для Debian/Ubuntu.
