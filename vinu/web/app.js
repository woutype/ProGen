const MAX_REFS = 4;

const appState = {
  config: {},
  chats: [],
  activeChatId: null,
  activePage: "chat",
  aspect: "3:4",
  quality: "Макс",
  attachedRefs: [],
  isGenerating: false,
  generatingChatId: null,
  generatingStage: "Генерация изображения...",
  generatingPercent: 0,
  generatingEtaSeconds: null,
  generatingPreviewSeq: 0,
  genAbortController: null,
  genCancelRequested: false,
  renameChatId: null,
  deleteChatId: null,
  serverCheckSeq: 0,
  localStatus: null,
  localPollTimer: null,
  updaterStatus: null,
  updaterPollTimer: null,
  wasNarrow: null,
  autoCollapsedSidebar: false,
  autoCollapsedHistory: false,
};

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  let data = null;
  try {
    data = await res.json();
  } catch {
    data = null;
  }
  if (!res.ok) {
    const err = new Error((data && data.error) || `HTTP ${res.status}`);
    err.data = data;
    throw err;
  }
  return data;
}

function pluralRu(n, one, few, many) {
  const mod10 = Math.abs(n) % 10;
  const mod100 = Math.abs(n) % 100;
  if (mod10 === 1 && mod100 !== 11) return `${n} ${one}`;
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)) return `${n} ${few}`;
  return `${n} ${many}`;
}

function formatBytes(bytes) {
  const n = Number(bytes) || 0;
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  if (n < 1024 * 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1)} MB`;
  return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

function formatEta(seconds) {
  if (seconds === null || seconds === undefined || Number.isNaN(Number(seconds))) {
    return "Расчёт времени...";
  }
  const s = Math.max(0, Math.round(Number(seconds)));
  if (s <= 0) return "Почти готово...";
  if (s < 60) return `Осталось ~${s} сек`;
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return rem > 0 ? `Осталось ~${m} мин ${rem} сек` : `Осталось ~${m} мин`;
}

function resultsDirLabel() {
  const dir = (appState.config.results_dir || "results").replace(/[\\/]+$/, "");
  return dir.split(/[\\/]/).pop() || "results";
}

function resizePromptInput() {
  const input = document.getElementById("prompt-input");
  if (!input) return;
  input.style.height = "auto";
  const maxH = Math.min(120, Math.max(44, Math.floor(window.innerHeight * 0.22)));
  input.style.height = `${Math.min(input.scrollHeight, maxH)}px`;
}

function setSidebarCollapsed(collapsed) {
  const sb = document.getElementById("sidebar");
  const btn = document.getElementById("btn-sidebar-toggle");
  if (!sb) return;
  sb.classList.toggle("expanded", !collapsed);
  sb.classList.toggle("collapsed", collapsed);
  if (btn) {
    btn.title = collapsed ? "Развернуть меню" : "Свернуть меню";
    btn.setAttribute("aria-label", btn.title);
  }
}

function setHistoryCollapsed(collapsed) {
  const panel = document.getElementById("history-panel");
  const bento = document.getElementById("chat-bento");
  if (panel) panel.classList.toggle("collapsed", collapsed);
  if (bento) bento.classList.toggle("history-collapsed", collapsed);
}

function applyResponsiveLayout() {
  const narrow = window.innerWidth <= 960;
  const sb = document.getElementById("sidebar");
  const hist = document.getElementById("history-panel");

  if (narrow && appState.wasNarrow !== true) {
    if (sb && sb.classList.contains("expanded")) {
      setSidebarCollapsed(true);
      appState.autoCollapsedSidebar = true;
    }
    if (hist && !hist.classList.contains("collapsed")) {
      setHistoryCollapsed(true);
      appState.autoCollapsedHistory = true;
    }
  } else if (!narrow && appState.wasNarrow === true) {
    if (appState.autoCollapsedSidebar) {
      setSidebarCollapsed(false);
      appState.autoCollapsedSidebar = false;
    }
    if (appState.autoCollapsedHistory) {
      setHistoryCollapsed(false);
      appState.autoCollapsedHistory = false;
    }
  }

  appState.wasNarrow = narrow;
  resizePromptInput();
  requestAnimationFrame(syncAllSliders);
}

window.__setWindowMaximized = function (isMax) {
  const shell = document.getElementById("app-shell");
  if (shell) shell.classList.toggle("maximized", Boolean(isMax));
  const btn = document.getElementById("btn-max");
  if (btn) {
    btn.title = isMax ? "Восстановить" : "Развернуть";
    btn.setAttribute("aria-label", btn.title);
  }
};

function showToast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("is-open");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => el.classList.remove("is-open"), 2200);
}

function openModal(id) {
  document.getElementById(id)?.classList.add("is-open");
}

function closeModal(id) {
  document.getElementById(id)?.classList.remove("is-open");
}

function imageUrl(absPath) {
  return `/api/image?path=${encodeURIComponent(absPath)}`;
}

function moveHorizSlider(groupId, activeBtn) {
  const group = document.getElementById(groupId);
  if (!group || !activeBtn) return;
  group.style.setProperty("--pill-x", `${activeBtn.offsetLeft}px`);
  group.style.setProperty("--pill-w", `${activeBtn.offsetWidth}px`);
}

function syncAllSliders() {
  ["aspect-seg", "quality-seg", "backend-mode-seg", "theme-pills"].forEach((id) => {
    const group = document.getElementById(id);
    const active = group?.querySelector(".active");
    if (active) moveHorizSlider(id, active);
  });
}

function applyTheme(accent) {
  document.documentElement.setAttribute("data-theme", accent || "emerald");
  let activeBtn = null;
  document.querySelectorAll(".theme-pill").forEach((btn) => {
    const isMatch = btn.dataset.accent === accent;
    btn.classList.toggle("active", isMatch);
    if (isMatch) activeBtn = btn;
  });
  if (activeBtn) {
    requestAnimationFrame(() => moveHorizSlider("theme-pills", activeBtn));
  }
}

function setSegmentedValue(groupId, val) {
  const group = document.getElementById(groupId);
  if (!group) return;
  let activeBtn = null;
  group.querySelectorAll(".seg-btn").forEach((btn) => {
    const isMatch = btn.dataset.val === val;
    btn.classList.toggle("active", isMatch);
    if (isMatch) activeBtn = btn;
  });
  if (activeBtn) {
    requestAnimationFrame(() => moveHorizSlider(groupId, activeBtn));
  }
}

function activeChat() {
  return appState.chats.find((c) => c.id === appState.activeChatId) || appState.chats[0];
}

function updateTopbar(animate = false) {
  const titleEl = document.getElementById("topbar-title");
  const subEl = document.getElementById("topbar-sub");
  const metaEl = document.getElementById("topbar-meta");
  const chat = activeChat();

  if (appState.activePage === "chat") {
    titleEl.textContent = "Чат";
    subEl.textContent = chat
      ? `${chat.title} • ${resultsDirLabel()}/${chat.folder_name}`
      : "Генерация изображений";
    const badgeName = document.getElementById("chat-active-name");
    if (badgeName && chat) badgeName.textContent = chat.title;
  } else if (appState.activePage === "server") {
    titleEl.textContent = "Сервер";
    subEl.textContent = "Подключение к Kaggle GPU и ComfyUI";
  } else if (appState.activePage === "local") {
    titleEl.textContent = "Локально";
    subEl.textContent = "Локальный ComfyUI, модели и загрузка";
  } else if (appState.activePage === "about") {
    titleEl.textContent = "Сведения";
    subEl.textContent = "Версия ProGen и автоматические обновления";
  } else {
    titleEl.textContent = "Настройки";
    subEl.textContent = "Сохранение, цветовая тема и кэш";
  }

  if (animate && metaEl) {
    metaEl.classList.remove("swap");
    void metaEl.offsetWidth;
    metaEl.classList.add("swap");
  }
}

function switchPage(page) {
  const changed = appState.activePage !== page;
  appState.activePage = page;
  const navList = document.getElementById("nav-list");

  document.querySelectorAll(".nav-item").forEach((btn) => {
    const isMatch = btn.dataset.page === page;
    btn.classList.toggle("active", isMatch);
    if (isMatch && navList) {
      navList.style.setProperty("--active-idx", btn.dataset.idx || "0");
    }
  });

  document.querySelectorAll(".page").forEach((sec) => {
    sec.classList.toggle("active", sec.id === `page-${page}`);
  });
  updateTopbar(changed);
  requestAnimationFrame(syncAllSliders);
}

function updateServerUI(status) {
  const online = Boolean(status && status.online);
  const isLocal = appState.config.backend_mode === "local";
  document.getElementById("sidebar-dot").classList.toggle("online", online);
  document.getElementById("sidebar-ping-ring").classList.toggle("online", online);
  const pill = document.getElementById("sidebar-status-pill");
  const modePrefix = isLocal ? "Локально" : "Онлайн";
  const text = online
    ? `${modePrefix} (${status.ping_ms} ms)`
    : (isLocal ? "Локально: офлайн" : "Офлайн");
  document.getElementById("sidebar-status-text").textContent = text;
  if (pill) pill.title = `Статус: ${text}`;

  document.getElementById("server-card-dot").classList.toggle("online", online);
  document.getElementById("server-card-state").textContent = online ? "Онлайн" : "Офлайн";
  document.getElementById("server-ping").textContent = online ? `${status.ping_ms} ms` : "—";
  document.getElementById("server-queue").textContent = pluralRu(
    status?.queue_size ?? 0,
    "задача",
    "задачи",
    "задач"
  );
  document.getElementById("server-gpu").textContent = online ? status.gpu_name : "—";
  document.getElementById("server-model").textContent = status?.model_name || "SDXL (RealVisXL 5.0)";
  document.getElementById("server-face").textContent = online
    ? (status?.face_engine || (status?.pulid_available ? "PuLID активен" : "PuLID не установлен"))
    : "—";
  document.getElementById("server-error").textContent = online ? "" : status?.error || "";
}

function updateHistorySizeUI(historySizeBytes) {
  document.getElementById("history-size-label").textContent =
    `Локальная история чатов: ${formatBytes(historySizeBytes)}`;
}

function updateSettingsUI(config, historySizeBytes) {
  document.getElementById("results-dir-input").value = config.results_dir || "";
  document.getElementById("toggle-autosave").checked = Boolean(config.autosave);
  const smartRefsEl = document.getElementById("toggle-smart-web-refs");
  if (smartRefsEl) smartRefsEl.checked = config.smart_web_refs !== false;
  document.getElementById("server-url-input").value = config.server_url || "";
  const localDirInput = document.getElementById("local-dir-input");
  if (localDirInput) localDirInput.value = config.local_dir || "";

  appState.aspect = config.default_aspect || "3:4";
  appState.quality = config.default_quality || "Макс";
  setSegmentedValue("aspect-seg", appState.aspect);
  setSegmentedValue("quality-seg", appState.quality);
  setSegmentedValue("backend-mode-seg", config.backend_mode || "server");

  updateHistorySizeUI(historySizeBytes);
  applyTheme(config.accent);
}

function stopLocalPolling() {
  if (appState.localPollTimer) {
    clearInterval(appState.localPollTimer);
    appState.localPollTimer = null;
  }
}

function ensureLocalPolling() {
  if (appState.localPollTimer) return;
  appState.localPollTimer = setInterval(async () => {
    try {
      const st = await api("/api/local/status");
      updateLocalUI(st);
    } catch {
      // Ignore transient poll errors
    }
  }, 700);
}

function updateLocalTierUI(st) {
  const tier = Number(st.tier || appState.config.local_tier || 3);
  const slider = document.getElementById("local-tier-slider");
  if (slider) {
    slider.value = String(tier);
    const pct = ((tier - 1) / 4) * 100;
    slider.style.setProperty("--tier-pct", `${pct}%`);
  }

  document.querySelectorAll("#local-tier-ticks .tier-tick").forEach((btn) => {
    btn.classList.toggle("active", Number(btn.dataset.tier) === tier);
  });

  const info = st.tier_info;
  if (!info) return;

  const badge = document.getElementById("local-tier-badge");
  if (badge) badge.textContent = `Уровень ${info.level} • ${info.title}`;

  const desc = document.getElementById("local-tier-desc");
  if (desc) desc.textContent = info.description || "";

  const sizeEl = document.getElementById("local-tier-size");
  if (sizeEl) sizeEl.textContent = `~${formatBytes(info.approx_bytes)}`;

  const vramEl = document.getElementById("local-tier-vram");
  if (vramEl) vramEl.textContent = info.vram_hint || "";

  const countEl = document.getElementById("local-tier-count");
  if (countEl) {
    countEl.textContent = pluralRu(info.file_count || 0, "файл", "файла", "файлов");
  }

  const featEl = document.getElementById("local-tier-features");
  if (featEl) {
    featEl.innerHTML = "";
    (info.features || []).forEach((feat) => {
      const pill = document.createElement("span");
      pill.className = "tier-feature-pill";
      pill.textContent = feat;
      featEl.appendChild(pill);
    });
  }
}

function updateLocalUI(st) {
  if (!st) return;
  appState.localStatus = st;
  updateLocalTierUI(st);

  const dirInput = document.getElementById("local-dir-input");
  if (dirInput && st.local_dir && document.activeElement !== dirInput) {
    dirInput.value = st.local_dir;
  }

  const pct = Number(st.percent) || 0;
  document.getElementById("local-dl-percent").textContent = `${pct}%`;
  document.getElementById("local-dl-bar").style.width = `${pct}%`;

  const speedText = st.speed_bps > 0 ? ` • ${formatBytes(st.speed_bps)}/s` : "";
  document.getElementById("local-dl-bytes").textContent =
    `${formatBytes(st.downloaded_bytes)} / ${formatBytes(st.total_bytes)}${speedText}`;

  const tierTitle = st.tier_info?.title ? ` (${st.tier_info.title})` : "";
  const stateLabels = {
    idle: `Готово к скачиванию${tierTitle} — загрузятся только модели выбранного уровня`,
    downloading: st.current_file
      ? `Скачивается: ${st.current_file}...`
      : "Скачивание файлов...",
    paused: "На паузе — после перезапуска продолжится с этого же места",
    stopped: "Загрузка остановлена — можно продолжить или удалить файлы",
    done: `Все модели уровня${tierTitle} скачаны и готовы к работе`,
    error: "Загрузка прервана из-за ошибки — можно продолжить с места обрыва",
  };
  document.getElementById("local-dl-status-text").textContent =
    stateLabels[st.state] || stateLabels.idle;

  const errEl = document.getElementById("local-dl-error");
  if (st.error) {
    errEl.textContent = st.error;
    errEl.classList.remove("hidden");
  } else {
    errEl.textContent = "";
    errEl.classList.add("hidden");
  }

  const startBtn = document.getElementById("btn-local-start");
  const startLbl = document.getElementById("btn-local-start-label");
  const pauseBtn = document.getElementById("btn-local-pause");
  const stopBtn = document.getElementById("btn-local-stop");
  const pruneBtn = document.getElementById("btn-local-prune");
  const pruneLbl = document.getElementById("btn-local-prune-label");
  const delBtn = document.getElementById("btn-local-delete");

  const isDl = st.state === "downloading";
  const hasAnyData = (st.downloaded_bytes || 0) > 0;
  const extraBytes = Number(st.extra_bytes) || 0;

  startBtn.classList.toggle("hidden", isDl || st.state === "done");
  startLbl.textContent =
    st.state === "paused" || st.state === "stopped" || st.state === "error" || hasAnyData
      ? "Продолжить загрузку"
      : "Скачать нужные файлы";

  pauseBtn.classList.toggle("hidden", !isDl);
  stopBtn.classList.toggle("hidden", !isDl && st.state !== "paused");
  if (pruneBtn && pruneLbl) {
    pruneBtn.classList.toggle("hidden", isDl || extraBytes <= 0);
    if (extraBytes > 0) {
      pruneLbl.textContent = `Очистить лишние (${formatBytes(extraBytes)})`;
    }
  }
  delBtn.classList.toggle("hidden", !isDl && !hasAnyData);

  if (isDl) {
    ensureLocalPolling();
  } else {
    stopLocalPolling();
  }

  const listEl = document.getElementById("local-files-list");
  listEl.innerHTML = "";
  (st.files || []).forEach((f) => {
    const row = document.createElement("div");
    row.className = "local-file-row";

    const badgeMap = {
      done: { txt: "Готово", cls: "done" },
      downloading: { txt: `${f.percent}%`, cls: "downloading" },
      paused: { txt: `Пауза ${f.percent}%`, cls: "paused" },
      stopped: { txt: `${f.percent}%`, cls: "paused" },
      pending: { txt: "Ожидает", cls: "" },
    };
    const b = badgeMap[f.status] || badgeMap.pending;

    const roleText = f.role ? ` • ${f.role}` : "";
    row.innerHTML = `
      <div class="local-file-info">
        <div class="local-file-name"><span class="local-file-title"></span><span class="local-file-tier-tag">Ур. ${f.min_tier || 1}</span></div>
        <div class="local-file-sub">${formatBytes(f.downloaded_bytes)} / ${formatBytes(f.total_bytes)}<span class="local-file-role"></span></div>
      </div>
      <div class="local-file-right">
        <span class="local-file-badge ${b.cls}">${b.txt}</span>
      </div>
    `;
    row.querySelector(".local-file-title").textContent = f.name;
    row.querySelector(".local-file-role").textContent = roleText;

    if (f.downloaded_bytes > 0 || f.status === "downloading") {
      const rmBtn = document.createElement("button");
      rmBtn.className = "icon-mini-btn del";
      rmBtn.title = "Удалить файл";
      rmBtn.innerHTML = `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>`;
      rmBtn.addEventListener("click", async () => {
        try {
          const next = await api("/api/local/download/delete", {
            method: "POST",
            body: JSON.stringify({ file_id: f.id }),
          });
          updateLocalUI(next);
          showToast(`Удалено: ${f.name}`);
        } catch (err) {
          showToast(`Ошибка удаления: ${err.message}`);
        }
      });
      row.querySelector(".local-file-right").appendChild(rmBtn);
    }

    listEl.appendChild(row);
  });
}

function stopUpdaterPolling() {
  if (appState.updaterPollTimer) {
    clearInterval(appState.updaterPollTimer);
    appState.updaterPollTimer = null;
  }
}

function ensureUpdaterPolling() {
  if (appState.updaterPollTimer) return;
  appState.updaterPollTimer = setInterval(async () => {
    try {
      const st = await api("/api/updater/status");
      updateUpdaterUI(st);
    } catch {
      // Ignore transient poll errors
    }
  }, 500);
}

function updateUpdaterUI(st) {
  if (!st) return;
  appState.updaterStatus = st;

  const verBadge = document.getElementById("about-version-badge");
  if (verBadge && st.current_version) {
    verBadge.textContent = `v${st.current_version}`;
  }
  const envChip = document.getElementById("about-env-chip");
  if (envChip) {
    const osLbl = st.os === "windows" ? "Windows" : (st.os === "macos" ? "macOS" : "Linux");
    const modeLbl = st.install_mode === "portable"
      ? "Portable"
      : (st.install_mode === "installed" ? "Установленная" : "Из исходников");
    envChip.textContent = `${osLbl} • ${modeLbl}`;
  }
  const repoChip = document.getElementById("about-repo-chip");
  if (repoChip && st.repo) repoChip.textContent = `github.com/${st.repo}`;

  const dot = document.getElementById("nav-update-dot");
  if (dot) {
    const showDot = ["available", "downloading", "ready"].includes(st.state);
    dot.classList.toggle("hidden", !showDot);
  }

  const pctEl = document.getElementById("updater-percent");
  const statusEl = document.getElementById("updater-status-text");
  const trackEl = document.getElementById("updater-track");
  const barEl = document.getElementById("updater-bar");
  const metaEl = document.getElementById("updater-meta");
  const assetEl = document.getElementById("updater-asset-name");
  const bytesEl = document.getElementById("updater-bytes");
  const errEl = document.getElementById("updater-error");
  const checkBtn = document.getElementById("btn-check-updates");
  const dlBtn = document.getElementById("btn-download-update");
  const restartBtn = document.getElementById("btn-restart-update");

  const isDl = st.state === "downloading";
  const isReady = st.state === "ready";
  const isAvail = st.state === "available";
  const isChecking = st.state === "checking";

  if (pctEl) pctEl.textContent = (isDl || isReady) ? `${st.percent || 0}%` : "";
  if (barEl) barEl.style.width = `${st.percent || 0}%`;
  if (trackEl) trackEl.classList.toggle("hidden", !isDl && !isReady);
  if (metaEl) metaEl.classList.toggle("hidden", !isDl && !isReady);
  if (assetEl) assetEl.textContent = st.asset_name || "";
  if (bytesEl) {
    const spd = st.speed_bps > 0 ? ` • ${formatBytes(st.speed_bps)}/s` : "";
    bytesEl.textContent = `${formatBytes(st.downloaded_bytes)} / ${formatBytes(st.total_bytes)}${spd}`;
  }

  const msgs = {
    idle: `Текущая версия v${st.current_version}. Обновления проверяются автоматически при запуске.`,
    checking: "Проверка обновлений на GitHub Releases...",
    up_to_date: `Установлена последняя версия (v${st.current_version}).`,
    available: `Доступна новая версия v${st.latest_version} (текущая v${st.current_version}).`,
    downloading: `Скачивается обновление v${st.latest_version}...`,
    ready: `Обновление v${st.latest_version} скачано и готово к установке.`,
    error: "Не удалось проверить или скачать обновление.",
  };
  if (statusEl) statusEl.textContent = msgs[st.state] || msgs.idle;

  if (errEl) {
    if (st.error) {
      errEl.textContent = st.error;
      errEl.classList.remove("hidden");
    } else {
      errEl.textContent = "";
      errEl.classList.add("hidden");
    }
  }

  if (checkBtn) checkBtn.disabled = isChecking || isDl;
  if (dlBtn) dlBtn.classList.toggle("hidden", !isAvail);
  if (restartBtn) restartBtn.classList.toggle("hidden", !isReady);

  if (isDl) {
    ensureUpdaterPolling();
  } else {
    stopUpdaterPolling();
  }
}

async function syncChatsWithDisk() {
  if (appState.isGenerating) return;
  try {
    const res = await api("/api/chats/sync");
    if (res && res.changed && Array.isArray(res.chats)) {
      appState.chats = res.chats;
      if (!appState.chats.some((c) => c.id === appState.activeChatId)) {
        appState.activeChatId = appState.chats[0]?.id;
      }
      renderHistory();
      renderChatFeed();
      if (res.history_size_bytes !== undefined) {
        updateHistorySizeUI(res.history_size_bytes);
      }
    }
  } catch {
    // Ignore transient sync errors
  }
}

function renderRefChips() {
  const row = document.getElementById("ref-chips-row");
  row.innerHTML = "";
  if (appState.attachedRefs.length === 0) {
    row.classList.add("hidden");
    return;
  }
  row.classList.remove("hidden");
  appState.attachedRefs.forEach((p) => {
    const chip = document.createElement("div");
    chip.className = "ref-chip";
    const name = p.split(/[\\/]/).pop() || p;

    const img = document.createElement("img");
    img.src = imageUrl(p);
    img.alt = "";

    const label = document.createElement("span");
    label.title = p;
    label.textContent = name;

    const removeBtn = document.createElement("button");
    removeBtn.title = "Убрать";
    removeBtn.setAttribute("aria-label", "Убрать");
    removeBtn.innerHTML = "&times;";
    removeBtn.addEventListener("click", () => {
      appState.attachedRefs = appState.attachedRefs.filter((x) => x !== p);
      renderRefChips();
    });

    chip.appendChild(img);
    chip.appendChild(label);
    chip.appendChild(removeBtn);
    row.appendChild(chip);
  });
}

function renderHistory() {
  const list = document.getElementById("history-list");
  list.innerHTML = "";
  const cur = activeChat();

  appState.chats.forEach((chat) => {
    const item = document.createElement("div");
    item.className = `history-item ${cur && chat.id === cur.id ? "active" : ""}`;

    item.innerHTML = `
      <div class="history-item-info">
        <div class="history-item-title"></div>
        <div class="history-item-count">Сообщений: ${chat.messages.length}</div>
      </div>
      <div class="history-item-actions">
        <button class="icon-mini-btn edit" title="Переименовать">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"><path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>
        </button>
        <button class="icon-mini-btn del" title="Удалить">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>
        </button>
      </div>
    `;
    item.querySelector(".history-item-title").textContent = chat.title;

    item.addEventListener("click", (e) => {
      if (e.target.closest(".history-item-actions")) return;
      appState.activeChatId = chat.id;
      renderHistory();
      renderChatFeed();
      if (window.innerWidth <= 960) {
        setHistoryCollapsed(true);
      }
    });

    item.querySelector(".edit").addEventListener("click", () => {
      appState.renameChatId = chat.id;
      const inp = document.getElementById("rename-input");
      inp.value = chat.title;
      openModal("rename-modal");
      setTimeout(() => inp.focus(), 60);
    });

    item.querySelector(".del").addEventListener("click", () => {
      if (appState.isGenerating && appState.generatingChatId === chat.id) {
        showToast("Сначала отмени активную генерацию");
        return;
      }
      appState.deleteChatId = chat.id;
      const txtEl = document.getElementById("confirm-delete-chat-text");
      if (txtEl) {
        txtEl.textContent = `Точно хотите удалить чат «${chat.title}»? Папка с сохранёнными генерациями (${chat.folder_name}) также будет удалена с диска.`;
      }
      openModal("confirm-delete-chat-modal");
    });

    list.appendChild(item);
  });
}

function renderChatFeed() {
  const chat = activeChat();
  if (!chat) return;

  updateTopbar(false);

  const feed = document.getElementById("chat-feed");
  feed.innerHTML = "";

  const isThisChatGenerating = appState.isGenerating && appState.generatingChatId === chat.id;

  if (chat.messages.length === 0 && !isThisChatGenerating) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.innerHTML = `
      <div class="empty-icon">
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l1.9 5.8L20 10.7l-5.1 3.7L16.8 20 12 16.5 7.2 20l1.9-5.6L4 10.7l6.1-1.9z"/></svg>
      </div>
      <h3></h3>
      <p class="muted-text">Опиши промпт или прикрепи 1+ фото-референсов. Имена известных людей и персонажей ProGen найдёт в интернете сам.</p>
    `;
    empty.querySelector("h3").textContent = `Чат «${chat.title}» готов к работе`;
    feed.appendChild(empty);
    return;
  }

  chat.messages.forEach((msg, idx) => {
    const row = document.createElement("div");
    row.className = `msg-row ${msg.role}`;
    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";

    if (msg.role === "user") {
      if (msg.ref_images && msg.ref_images.length > 0) {
        const refs = document.createElement("div");
        refs.className = "msg-refs";
        msg.ref_images.slice(0, MAX_REFS).forEach((p) => {
          const img = document.createElement("img");
          img.className = "msg-ref-thumb";
          img.src = imageUrl(p);
          img.alt = "";
          img.addEventListener("error", () => {
            img.classList.add("img-missing");
          });
          refs.appendChild(img);
        });
        bubble.appendChild(refs);
      }
      const txt = document.createElement("div");
      txt.className = "msg-text";
      txt.textContent = msg.text;
      const foot = document.createElement("div");
      foot.className = "msg-user-foot";
      const meta = document.createElement("div");
      meta.className = "msg-meta";
      meta.textContent = `${msg.aspect} • ${msg.quality}`;
      foot.appendChild(meta);

      if (!String(msg.id || "").startsWith("temp-")) {
        const uActions = document.createElement("div");
        uActions.className = "msg-user-actions";

        const editBtn = document.createElement("button");
        editBtn.className = "icon-mini-btn";
        editBtn.title = "Изменить";
        editBtn.innerHTML = `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"><path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>`;
        editBtn.addEventListener("click", async () => {
          if (appState.isGenerating) return;
          const input = document.getElementById("prompt-input");
          input.value = msg.text || "";
          resizePromptInput();
          appState.attachedRefs = [...(msg.ref_images || [])].slice(0, MAX_REFS);
          if (msg.aspect) {
            appState.aspect = msg.aspect;
            setSegmentedValue("aspect-seg", appState.aspect);
          }
          if (msg.quality) {
            appState.quality = msg.quality;
            setSegmentedValue("quality-seg", appState.quality);
          }
          renderRefChips();
          input.focus();
          try {
            const res = await api(
              `/api/chats/${encodeURIComponent(chat.id)}/messages/${encodeURIComponent(msg.id)}`,
              { method: "DELETE" }
            );
            if (res.chat) {
              const cIdx = appState.chats.findIndex((c) => c.id === res.chat.id);
              if (cIdx >= 0) appState.chats[cIdx] = res.chat;
              renderHistory();
              renderChatFeed();
              updateHistorySizeUI(res.history_size_bytes);
            }
          } catch (err) {
            showToast(`Ошибка: ${err.message}`);
          }
        });

        const delBtn = document.createElement("button");
        delBtn.className = "icon-mini-btn del";
        delBtn.title = "Удалить запрос и ответ";
        delBtn.innerHTML = `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>`;
        delBtn.addEventListener("click", async () => {
          if (appState.isGenerating) return;
          try {
            const res = await api(
              `/api/chats/${encodeURIComponent(chat.id)}/messages/${encodeURIComponent(msg.id)}`,
              { method: "DELETE" }
            );
            if (res.chat) {
              const cIdx = appState.chats.findIndex((c) => c.id === res.chat.id);
              if (cIdx >= 0) appState.chats[cIdx] = res.chat;
              renderHistory();
              renderChatFeed();
              updateHistorySizeUI(res.history_size_bytes);
            }
          } catch (err) {
            showToast(`Ошибка удаления: ${err.message}`);
          }
        });

        uActions.appendChild(editBtn);
        uActions.appendChild(delBtn);
        foot.appendChild(uActions);
      }

      bubble.appendChild(txt);
      bubble.appendChild(foot);
    } else {
      const isErr = !msg.image_path && String(msg.text || "").startsWith("Ошибка");
      if (isErr) bubble.classList.add("error");
      if (msg.image_path) {
        const img = document.createElement("img");
        img.className = "gen-image";
        img.src = imageUrl(msg.image_path);
        img.alt = "Результат генерации";
        img.addEventListener("error", () => {
          const fallback = document.createElement("div");
          fallback.className = "img-missing-box";
          fallback.textContent = "Файл изображения не найден на диске";
          img.replaceWith(fallback);
        });
        img.addEventListener("click", () => {
          document.getElementById("lightbox-img").src = imageUrl(msg.image_path);
          openModal("lightbox-modal");
        });
        bubble.appendChild(img);
      }
      if (msg.text) {
        const cap = document.createElement("div");
        cap.className = isErr ? "msg-error-text" : "msg-meta";
        cap.textContent = msg.text;
        bubble.appendChild(cap);
      }
      const actions = document.createElement("div");
      actions.className = "msg-actions";

      if (msg.image_path) {
        const dl = document.createElement("button");
        dl.className = "chip-action";
        dl.innerHTML = `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg><span>Скачать</span>`;
        dl.addEventListener("click", async () => {
          try {
            const res = await api("/api/native/download-image", {
              method: "POST",
              body: JSON.stringify({ path: msg.image_path }),
            });
            if (res.saved) showToast("Изображение сохранено");
          } catch (err) {
            showToast(`Не удалось сохранить: ${err.message}`);
          }
        });
        actions.appendChild(dl);

        const copyImg = document.createElement("button");
        copyImg.className = "chip-action";
        copyImg.innerHTML = `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="11" height="11" rx="2.5"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg><span>Скопировать</span>`;
        copyImg.addEventListener("click", async () => {
          try {
            const res = await api("/api/native/copy-image", {
              method: "POST",
              body: JSON.stringify({ path: msg.image_path }),
            });
            showToast(res && res.ok ? "Изображение скопировано" : "Не удалось скопировать");
          } catch (err) {
            showToast(`Не удалось скопировать: ${err.message}`);
          }
        });
        actions.appendChild(copyImg);
      } else if (msg.text) {
        const copyBtn = document.createElement("button");
        copyBtn.className = "chip-action";
        copyBtn.innerHTML = `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="11" height="11" rx="2.5"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg><span>Копировать</span>`;
        copyBtn.addEventListener("click", async () => {
          try {
            const res = await api("/api/native/copy-text", {
              method: "POST",
              body: JSON.stringify({ text: msg.text }),
            });
            if (res && res.ok) {
              showToast("Текст скопирован");
              return;
            }
          } catch {
            // Fallback to Web Clipboard API
          }
          try {
            await navigator.clipboard.writeText(msg.text);
            showToast("Текст скопирован");
          } catch {
            showToast("Выдели текст мышкой и нажми Ctrl+C");
          }
        });
        actions.appendChild(copyBtn);
      }

      const retry = document.createElement("button");
      retry.className = "chip-action";
      retry.innerHTML = `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg><span>Повторить</span>`;
      retry.addEventListener("click", () => {
        if (appState.isGenerating) return;
        let prev = null;
        for (let i = idx - 1; i >= 0; i -= 1) {
          if (chat.messages[i].role === "user") {
            prev = chat.messages[i];
            break;
          }
        }
        if (prev) {
          runGeneration(prev.text, prev.ref_images || [], prev.aspect, prev.quality);
        }
      });
      actions.appendChild(retry);

      if (msg.image_path) {
        const toRef = document.createElement("button");
        toRef.className = "chip-action";
        toRef.innerHTML = `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="4"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="M21 15l-5-5L5 21"/></svg><span>В реф.</span>`;
        toRef.addEventListener("click", () => {
          if (appState.attachedRefs.includes(msg.image_path)) {
            showToast("Уже в референсах");
            return;
          }
          if (appState.attachedRefs.length >= MAX_REFS) {
            showToast(`Максимум ${MAX_REFS} фото-референса`);
            return;
          }
          appState.attachedRefs.push(msg.image_path);
          renderRefChips();
          showToast("Добавлено в референсы");
        });
        actions.appendChild(toRef);
      }

      const delAns = document.createElement("button");
      delAns.className = "chip-action";
      delAns.innerHTML = `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg><span>Удалить</span>`;
      delAns.addEventListener("click", async () => {
        if (appState.isGenerating) return;
        try {
          const res = await api(
            `/api/chats/${encodeURIComponent(chat.id)}/messages/${encodeURIComponent(msg.id)}`,
            { method: "DELETE" }
          );
          if (res.chat) {
            const cIdx = appState.chats.findIndex((c) => c.id === res.chat.id);
            if (cIdx >= 0) appState.chats[cIdx] = res.chat;
            renderHistory();
            renderChatFeed();
            updateHistorySizeUI(res.history_size_bytes);
          }
        } catch (err) {
          showToast(`Ошибка удаления: ${err.message}`);
        }
      });
      actions.appendChild(delAns);

      bubble.appendChild(actions);
    }

    row.appendChild(bubble);
    feed.appendChild(row);
  });

  if (isThisChatGenerating) {
    const row = document.createElement("div");
    row.className = "msg-row assistant";
    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";

    const shimmer = document.createElement("div");
    shimmer.className = "shimmer-box";
    shimmer.id = "gen-progress-box";

    const previewImg = document.createElement("img");
    previewImg.className = "gen-live-preview hidden";
    previewImg.id = "gen-live-preview";
    previewImg.alt = "Процесс генерации";
    if (appState.generatingPreviewSeq > 0) {
      previewImg.src = `/api/generate/preview?s=${appState.generatingPreviewSeq}`;
      previewImg.classList.remove("hidden");
      shimmer.classList.add("has-preview");
    }

    const stageEl = document.createElement("span");
    stageEl.className = "shimmer-stage";
    stageEl.id = "gen-stage-label";
    stageEl.textContent = appState.generatingStage || "Генерация изображения...";

    const headRow = document.createElement("div");
    headRow.className = "gen-progress-head";
    const pctEl = document.createElement("span");
    pctEl.className = "gen-progress-pct";
    pctEl.id = "gen-progress-pct";
    pctEl.textContent = `${appState.generatingPercent || 0}%`;

    const etaEl = document.createElement("span");
    etaEl.className = "gen-progress-eta";
    etaEl.id = "gen-progress-eta";
    etaEl.textContent = formatEta(appState.generatingEtaSeconds);

    headRow.appendChild(pctEl);
    headRow.appendChild(etaEl);

    const track = document.createElement("div");
    track.className = "gen-progress-track";
    const fill = document.createElement("div");
    fill.className = "gen-progress-fill";
    fill.id = "gen-progress-fill";
    fill.style.width = `${appState.generatingPercent || 0}%`;
    track.appendChild(fill);

    const cancelBtn = document.createElement("button");
    cancelBtn.className = "danger-btn gen-cancel-btn";
    cancelBtn.textContent = "Отменить";
    cancelBtn.addEventListener("click", async () => {
      cancelBtn.disabled = true;
      cancelBtn.textContent = "Отмена...";
      appState.genCancelRequested = true;
      const ctrl = appState.genAbortController;
      const forceAbortTimer = setTimeout(() => {
        if (ctrl && !ctrl.signal.aborted) ctrl.abort();
      }, 1500);
      try {
        await api("/api/generate/cancel", { method: "POST" });
      } catch {
        clearTimeout(forceAbortTimer);
        if (ctrl && !ctrl.signal.aborted) ctrl.abort();
      }
    });

    shimmer.appendChild(previewImg);
    shimmer.appendChild(stageEl);
    shimmer.appendChild(track);
    shimmer.appendChild(headRow);
    shimmer.appendChild(cancelBtn);
    bubble.appendChild(shimmer);
    row.appendChild(bubble);
    feed.appendChild(row);
  }

  feed.scrollTop = feed.scrollHeight;
}

async function runGeneration(prompt, refImages, aspect, quality) {
  if (appState.isGenerating) return;
  const chat = activeChat();
  if (!chat) return;

  const tempId = `temp-${Date.now()}`;
  chat.messages.push({
    id: tempId,
    role: "user",
    text: prompt,
    ref_images: refImages,
    aspect,
    quality,
  });

  appState.isGenerating = true;
  appState.generatingChatId = chat.id;
  appState.generatingStage = "Подготовка...";
  appState.generatingPercent = 1;
  appState.generatingEtaSeconds = null;
  appState.generatingPreviewSeq = 0;
  appState.genCancelRequested = false;
  appState.genAbortController = new AbortController();
  document.getElementById("btn-send").disabled = true;
  renderHistory();
  renderChatFeed();

  const statusTimer = setInterval(async () => {
    try {
      const st = await api("/api/generate/status");
      if (st && st.active) {
        if (st.stage) {
          appState.generatingStage = st.stage;
          const label = document.getElementById("gen-stage-label");
          if (label) label.textContent = st.stage;
        }
        const pct = Math.max(0, Math.min(100, Number(st.percent) || 0));
        appState.generatingPercent = pct;
        const pctEl = document.getElementById("gen-progress-pct");
        if (pctEl) pctEl.textContent = `${pct}%`;
        const fillEl = document.getElementById("gen-progress-fill");
        if (fillEl) fillEl.style.width = `${pct}%`;

        appState.generatingEtaSeconds =
          st.eta_seconds !== undefined ? st.eta_seconds : null;
        const etaEl = document.getElementById("gen-progress-eta");
        if (etaEl) etaEl.textContent = formatEta(appState.generatingEtaSeconds);

        const pseq = Number(st.preview_seq) || 0;
        if (pseq > appState.generatingPreviewSeq) {
          appState.generatingPreviewSeq = pseq;
          const imgEl = document.getElementById("gen-live-preview");
          const boxEl = document.getElementById("gen-progress-box");
          if (imgEl) {
            imgEl.src = `/api/generate/preview?s=${pseq}`;
            imgEl.classList.remove("hidden");
          }
          if (boxEl) boxEl.classList.add("has-preview");
        }
      }
    } catch {
      // Ignore transient status poll errors
    }
  }, 350);

  try {
    const res = await api("/api/generate", {
      method: "POST",
      signal: appState.genAbortController.signal,
      body: JSON.stringify({
        chat_id: chat.id,
        prompt,
        ref_images: refImages,
        aspect,
        quality,
      }),
    });
    if (res.chat) {
      const idx = appState.chats.findIndex((c) => c.id === res.chat.id);
      if (idx >= 0) appState.chats[idx] = res.chat;
      updateHistorySizeUI(res.history_size_bytes);
    }
    if (res.server_status) {
      updateServerUI(res.server_status);
    }
    if (res.cancelled) {
      showToast("Генерация отменена");
    }
  } catch (err) {
    if (err.name === "AbortError" || appState.genCancelRequested) {
      try {
        const snap = await api("/api/state");
        if (snap && snap.chats) {
          appState.chats = snap.chats;
          updateHistorySizeUI(snap.history_size_bytes);
        }
      } catch {
        chat.messages = chat.messages.filter((m) => m.id !== tempId);
      }
      showToast("Генерация отменена");
    } else {
      if (err.data && err.data.chat) {
        const idx = appState.chats.findIndex((c) => c.id === err.data.chat.id);
        if (idx >= 0) appState.chats[idx] = err.data.chat;
        updateHistorySizeUI(err.data.history_size_bytes);
      } else {
        chat.messages = chat.messages.filter((m) => m.id !== tempId);
      }
      if (err.data && err.data.server_status) {
        updateServerUI(err.data.server_status);
      }
      showToast(`Ошибка генерации: ${err.message}`);
    }
  } finally {
    clearInterval(statusTimer);
    appState.isGenerating = false;
    appState.generatingChatId = null;
    appState.genAbortController = null;
    appState.genCancelRequested = false;
    appState.generatingStage = "Генерация изображения...";
    appState.generatingPercent = 0;
    appState.generatingEtaSeconds = null;
    appState.generatingPreviewSeq = 0;
    document.getElementById("btn-send").disabled = false;
    renderHistory();
    renderChatFeed();
  }
}

async function handleSend() {
  if (appState.isGenerating) return;
  const input = document.getElementById("prompt-input");
  const prompt = input.value.trim();
  if (!prompt && appState.attachedRefs.length === 0) return;

  const refs = [...appState.attachedRefs];
  input.value = "";
  resizePromptInput();
  appState.attachedRefs = [];
  renderRefChips();

  await runGeneration(prompt || "Портрет по референсу", refs, appState.aspect, appState.quality);
}

function attachRefPaths(paths, toastOnAdd = "") {
  let added = 0;
  let clipped = false;
  (paths || []).forEach((p) => {
    if (!p || appState.attachedRefs.includes(p)) return;
    if (appState.attachedRefs.length >= MAX_REFS) {
      clipped = true;
      return;
    }
    appState.attachedRefs.push(p);
    added += 1;
  });
  if (added > 0) {
    renderRefChips();
    if (toastOnAdd) showToast(toastOnAdd);
  }
  if (clipped) showToast(`Максимум ${MAX_REFS} фото-референса`);
  return added;
}

function readFileAsDataUrl(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error("Не удалось прочитать буфер"));
    reader.readAsDataURL(blob);
  });
}

async function pasteFromNativeClipboard() {
  try {
    const res = await api("/api/native/paste-clipboard-image", { method: "POST" });
    if (res && Array.isArray(res.paths) && res.paths.length > 0) {
      attachRefPaths(res.paths, "Фото вставлено из буфера");
      return true;
    }
  } catch {
    // Ignore clipboard read errors
  }
  return false;
}

function bindEvents() {
  // Collapsible Sweek sidebar
  document.getElementById("btn-sidebar-toggle").addEventListener("click", () => {
    const sb = document.getElementById("sidebar");
    const isExpanded = sb.classList.contains("expanded");
    setSidebarCollapsed(isExpanded);
    appState.autoCollapsedSidebar = false;
  });

  // Window drag & controls
  document.querySelectorAll(".drag-region").forEach((el) => {
    el.addEventListener("mousedown", (e) => {
      if (e.button === 0 && !e.target.closest("button, input")) {
        api("/api/window/drag", { method: "POST" });
      }
    });
    el.addEventListener("dblclick", (e) => {
      if (!e.target.closest("button, input")) {
        api("/api/window/maximize", { method: "POST" });
      }
    });
  });

  document.getElementById("btn-min").addEventListener("click", () => api("/api/window/minimize", { method: "POST" }));
  document.getElementById("btn-max").addEventListener("click", () => api("/api/window/maximize", { method: "POST" }));
  document.getElementById("btn-close").addEventListener("click", () => api("/api/window/close", { method: "POST" }));

  // Navigation
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchPage(btn.dataset.page));
  });
  document.getElementById("sidebar-status-pill").addEventListener("click", () => {
    switchPage(appState.config.backend_mode === "local" ? "local" : "server");
  });

  // Segmented controls (persisted to config)
  document.querySelectorAll("#aspect-seg .seg-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      appState.aspect = btn.dataset.val;
      setSegmentedValue("aspect-seg", appState.aspect);
      try {
        const res = await api("/api/settings", {
          method: "POST",
          body: JSON.stringify({ default_aspect: appState.aspect }),
        });
        if (res.config) appState.config = res.config;
      } catch {
        // Keep local selection even if persistence fails
      }
    });
  });
  document.querySelectorAll("#quality-seg .seg-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      appState.quality = btn.dataset.val;
      setSegmentedValue("quality-seg", appState.quality);
      try {
        const res = await api("/api/settings", {
          method: "POST",
          body: JSON.stringify({ default_quality: appState.quality }),
        });
        if (res.config) appState.config = res.config;
      } catch {
        // Keep local selection even if persistence fails
      }
    });
  });

  // Chat composer & history
  document.getElementById("btn-toggle-history").addEventListener("click", () => {
    const panel = document.getElementById("history-panel");
    const willCollapse = !panel.classList.contains("collapsed");
    setHistoryCollapsed(willCollapse);
    appState.autoCollapsedHistory = false;
  });

  // Close overlay history drawer when clicking inside chat card on narrow windows
  document.querySelector(".chat-card").addEventListener("mousedown", (e) => {
    if (window.innerWidth > 960) return;
    if (e.target.closest("#btn-toggle-history")) return;
    const panel = document.getElementById("history-panel");
    if (panel && !panel.classList.contains("collapsed")) {
      setHistoryCollapsed(true);
    }
  });

  document.getElementById("btn-new-chat").addEventListener("click", async () => {
    try {
      const res = await api("/api/chats", { method: "POST", body: "{}" });
      if (res.chat) {
        appState.chats.unshift(res.chat);
        appState.activeChatId = res.chat.id;
        renderHistory();
        renderChatFeed();
        if (res.history_size_bytes !== undefined) {
          updateHistorySizeUI(res.history_size_bytes);
        }
      }
    } catch (err) {
      showToast(`Ошибка создания чата: ${err.message}`);
    }
  });

  document.getElementById("btn-add-photo").addEventListener("click", async () => {
    try {
      const res = await api("/api/native/pick-photos", { method: "POST" });
      attachRefPaths(res.paths || []);
    } catch (err) {
      showToast(`Не удалось выбрать фото: ${err.message}`);
    }
  });

  // Ctrl+V image paste (works with screenshots, browser "Copy image", and copied files)
  document.addEventListener("paste", async (e) => {
    if (appState.activePage !== "chat") return;
    if (document.querySelector(".modal-backdrop.is-open")) return;

    const items = Array.from(e.clipboardData?.items || []);
    const imageItems = items.filter((it) => it.type && it.type.startsWith("image/"));
    if (imageItems.length > 0) {
      e.preventDefault();
      const savedPaths = [];
      for (const item of imageItems.slice(0, MAX_REFS)) {
        const blob = item.getAsFile();
        if (!blob) continue;
        try {
          const dataUrl = await readFileAsDataUrl(blob);
          const res = await api("/api/native/paste-image", {
            method: "POST",
            body: JSON.stringify({ data_url: dataUrl }),
          });
          if (res && res.path) savedPaths.push(res.path);
        } catch (err) {
          showToast(`Не удалось вставить фото: ${err.message}`);
        }
      }
      if (savedPaths.length > 0) {
        attachRefPaths(savedPaths, "Фото вставлено из буфера");
      }
      return;
    }

    const plainText = e.clipboardData?.getData("text/plain") || "";
    if (!plainText) {
      const ok = await pasteFromNativeClipboard();
      if (ok) e.preventDefault();
    }
  });

  document.addEventListener("keydown", async (e) => {
    if (appState.activePage !== "chat") return;
    if (document.querySelector(".modal-backdrop.is-open")) return;
    const isPasteKey =
      (e.ctrlKey || e.metaKey) &&
      !e.altKey &&
      (e.code === "KeyV" || String(e.key || "").toLowerCase() === "v");
    if (!isPasteKey) return;
    const tag = document.activeElement?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA") return;
    const ok = await pasteFromNativeClipboard();
    if (ok) e.preventDefault();
  });

  document.getElementById("btn-send").addEventListener("click", handleSend);
  const promptInput = document.getElementById("prompt-input");
  promptInput.addEventListener("input", resizePromptInput);
  promptInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  });

  // Modals: backdrop click & Escape key
  document.querySelectorAll(".modal-backdrop").forEach((backdrop) => {
    backdrop.addEventListener("click", (e) => {
      if (e.target === backdrop) closeModal(backdrop.id);
    });
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      document.querySelectorAll(".modal-backdrop.is-open").forEach((m) => closeModal(m.id));
    }
  });

  // Rename modal
  const submitRename = async () => {
    const title = document.getElementById("rename-input").value.trim();
    if (title && appState.renameChatId) {
      try {
        const res = await api(`/api/chats/${encodeURIComponent(appState.renameChatId)}/rename`, {
          method: "POST",
          body: JSON.stringify({ title }),
        });
        if (res.chat) {
          const idx = appState.chats.findIndex((c) => c.id === res.chat.id);
          if (idx >= 0) appState.chats[idx] = res.chat;
          renderHistory();
          renderChatFeed();
        }
      } catch (err) {
        showToast(`Ошибка переименования: ${err.message}`);
      }
    }
    closeModal("rename-modal");
  };
  document.getElementById("rename-cancel").addEventListener("click", () => closeModal("rename-modal"));
  document.getElementById("rename-save").addEventListener("click", submitRename);
  document.getElementById("rename-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      submitRename();
    }
  });

  // Lightbox
  document.getElementById("lightbox-close").addEventListener("click", () => closeModal("lightbox-modal"));

  // Server page
  const checkServer = async () => {
    const btn = document.getElementById("btn-check-server");
    if (btn.disabled) return;
    const url = document.getElementById("server-url-input").value.trim();
    const seq = ++appState.serverCheckSeq;
    btn.disabled = true;
    btn.textContent = "Проверка...";
    try {
      const status = await api("/api/server/check", {
        method: "POST",
        body: JSON.stringify({ url }),
      });
      if (seq === appState.serverCheckSeq) {
        appState.config.server_url = url;
        updateServerUI(status);
      }
    } catch (err) {
      showToast(`Ошибка проверки: ${err.message}`);
    } finally {
      btn.disabled = false;
      btn.innerHTML = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg><span>Проверить</span>`;
    }
  };
  document.getElementById("btn-check-server").addEventListener("click", checkServer);
  document.getElementById("server-url-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      checkServer();
    }
  });

  document.getElementById("btn-kaggle-guide").addEventListener("click", () => openModal("guide-modal"));
  document.getElementById("guide-close").addEventListener("click", () => closeModal("guide-modal"));
  document.getElementById("btn-copy-script").addEventListener("click", async () => {
    try {
      const res = await api("/api/native/copy-script", { method: "POST" });
      showToast(res.ok ? "Скрипт скопирован в буфер обмена" : "Не удалось скопировать скрипт");
    } catch (err) {
      showToast(`Ошибка копирования: ${err.message}`);
    }
  });

  // Local tab controls
  document.querySelectorAll("#backend-mode-seg .seg-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const mode = btn.dataset.val;
      setSegmentedValue("backend-mode-seg", mode);
      try {
        const res = await api("/api/settings", {
          method: "POST",
          body: JSON.stringify({ backend_mode: mode }),
        });
        if (res.config) appState.config = res.config;
        const seq = ++appState.serverCheckSeq;
        const status = await api("/api/server/check", {
          method: "POST",
          body: JSON.stringify(
            mode === "local" ? { mode: "local" } : { url: appState.config.server_url }
          ),
        });
        if (seq === appState.serverCheckSeq) updateServerUI(status);
        showToast(mode === "local" ? "Режим: Локально (ПК)" : "Режим: Через сервер");
      } catch (err) {
        showToast(`Ошибка переключения режима: ${err.message}`);
      }
    });
  });

  document.getElementById("btn-check-local").addEventListener("click", async () => {
    const btn = document.getElementById("btn-check-local");
    if (btn.disabled) return;
    btn.disabled = true;
    try {
      const seq = ++appState.serverCheckSeq;
      const status = await api("/api/server/check", {
        method: "POST",
        body: JSON.stringify({ mode: "local" }),
      });
      if (seq === appState.serverCheckSeq && appState.config.backend_mode === "local") {
        updateServerUI(status);
      }
      showToast(
        status.online
          ? `Локальный ComfyUI онлайн (${status.gpu_name})`
          : `Локальный ComfyUI не запущен (${status.error || "127.0.0.1:8188"})`
      );
    } catch (err) {
      showToast(`Ошибка проверки: ${err.message}`);
    } finally {
      btn.disabled = false;
    }
  });

  const applyTypedLocalFolder = async (rawPath) => {
    const cleaned = String(rawPath || "").trim();
    if (!cleaned) return null;
    try {
      const st = await api("/api/local/set-folder", {
        method: "POST",
        body: JSON.stringify({ path: cleaned }),
      });
      if (st && st.local_dir) {
        appState.config.local_dir = st.local_dir;
        updateLocalUI(st);
        const foundCount = (st.files || []).filter((f) => f.status === "done").length;
        showToast(
          foundCount > 0
            ? `Папка применена • найдено готовых моделей: ${foundCount}`
            : "Папка для моделей обновлена"
        );
      }
      return st;
    } catch (err) {
      showToast(`Ошибка пути: ${err.message}`);
      return null;
    }
  };

  const localDirInputEl = document.getElementById("local-dir-input");
  document.getElementById("btn-apply-local-folder")?.addEventListener("click", () => {
    applyTypedLocalFolder(localDirInputEl?.value);
  });
  localDirInputEl?.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      applyTypedLocalFolder(localDirInputEl.value);
    }
  });

  document.getElementById("btn-pick-local-folder").addEventListener("click", async () => {
    try {
      const st = await api("/api/local/pick-folder", { method: "POST" });
      if (st && st.local_dir) {
        appState.config.local_dir = st.local_dir;
        updateLocalUI(st);
        const foundCount = (st.files || []).filter((f) => f.status === "done").length;
        if (foundCount > 0) {
          showToast(`Найдено готовых моделей: ${foundCount}`);
        }
      }
    } catch (err) {
      showToast(`Ошибка выбора папки: ${err.message}`);
    }
  });

  document.getElementById("btn-open-local-folder").addEventListener("click", async () => {
    try {
      const res = await api("/api/local/open-folder", { method: "POST" });
      if (!res.ok) showToast(res.error || "Не удалось открыть папку");
    } catch (err) {
      showToast(`Не удалось открыть папку: ${err.message}`);
    }
  });

  const startLocalDownloadNow = async () => {
    try {
      const st = await api("/api/local/download/start", { method: "POST" });
      updateLocalUI(st);
    } catch (err) {
      showToast(`Ошибка запуска загрузки: ${err.message}`);
    }
  };

  document.getElementById("btn-local-start").addEventListener("click", async () => {
    const cur = appState.localStatus;
    const isFresh = !cur || (cur.state === "idle" && (cur.downloaded_bytes || 0) === 0);
    if (isFresh) {
      const modalInput = document.getElementById("local-dl-modal-input");
      const modalHint = document.getElementById("local-dl-modal-hint");
      if (modalInput) {
        modalInput.value =
          document.getElementById("local-dir-input")?.value ||
          cur?.local_dir ||
          appState.config.local_dir ||
          "";
      }
      if (modalHint && cur?.tier_info) {
        modalHint.textContent = `Уровень «${cur.tier_info.title}» (~${formatBytes(cur.tier_info.approx_bytes)}). Укажи папку для скачивания — если там уже лежат модели, ProGen подтянет их автоматически.`;
      }
      openModal("local-dl-path-modal");
      return;
    }
    await startLocalDownloadNow();
  });

  document.getElementById("local-dl-modal-browse")?.addEventListener("click", async () => {
    try {
      const st = await api("/api/local/pick-folder", { method: "POST" });
      if (st && st.local_dir) {
        appState.config.local_dir = st.local_dir;
        updateLocalUI(st);
        const modalInput = document.getElementById("local-dl-modal-input");
        if (modalInput) modalInput.value = st.local_dir;
      }
    } catch (err) {
      showToast(`Ошибка выбора папки: ${err.message}`);
    }
  });

  document.getElementById("local-dl-modal-cancel")?.addEventListener("click", () => {
    closeModal("local-dl-path-modal");
  });

  document.getElementById("local-dl-modal-confirm")?.addEventListener("click", async () => {
    const modalInput = document.getElementById("local-dl-modal-input");
    const chosen = (modalInput?.value || "").trim();
    closeModal("local-dl-path-modal");
    if (chosen && chosen !== appState.localStatus?.local_dir) {
      const st = await applyTypedLocalFolder(chosen);
      if (st && st.state === "done") {
        showToast("Все модели уже есть в выбранной папке!");
        return;
      }
    }
    await startLocalDownloadNow();
  });

  document.getElementById("btn-local-pause").addEventListener("click", async () => {
    try {
      const st = await api("/api/local/download/pause", { method: "POST" });
      updateLocalUI(st);
      showToast("Загрузка поставлена на паузу");
    } catch (err) {
      showToast(`Ошибка паузы: ${err.message}`);
    }
  });

  document.getElementById("btn-local-stop").addEventListener("click", async () => {
    try {
      const st = await api("/api/local/download/stop", { method: "POST" });
      updateLocalUI(st);
      showToast("Загрузка остановлена");
    } catch (err) {
      showToast(`Ошибка остановки: ${err.message}`);
    }
  });

  // Local quality tier 5-step slider
  const applyLocalTier = async (tierVal) => {
    const tier = Math.max(1, Math.min(5, Number(tierVal) || 3));
    const slider = document.getElementById("local-tier-slider");
    if (slider) {
      slider.value = String(tier);
      slider.style.setProperty("--tier-pct", `${((tier - 1) / 4) * 100}%`);
    }
    try {
      const res = await api("/api/local/tier", {
        method: "POST",
        body: JSON.stringify({ tier }),
      });
      if (res.config) appState.config = res.config;
      if (res.local_status) updateLocalUI(res.local_status);
    } catch (err) {
      showToast(`Ошибка смены уровня: ${err.message}`);
    }
  };

  const tierSlider = document.getElementById("local-tier-slider");
  if (tierSlider) {
    tierSlider.addEventListener("input", () => {
      const tier = Number(tierSlider.value) || 3;
      tierSlider.style.setProperty("--tier-pct", `${((tier - 1) / 4) * 100}%`);
      document.querySelectorAll("#local-tier-ticks .tier-tick").forEach((btn) => {
        btn.classList.toggle("active", Number(btn.dataset.tier) === tier);
      });
    });
    tierSlider.addEventListener("change", () => applyLocalTier(tierSlider.value));
  }

  document.querySelectorAll("#local-tier-ticks .tier-tick").forEach((btn) => {
    btn.addEventListener("click", () => applyLocalTier(btn.dataset.tier));
  });

  const pruneBtn = document.getElementById("btn-local-prune");
  if (pruneBtn) {
    pruneBtn.addEventListener("click", async () => {
      try {
        const st = await api("/api/local/download/prune", { method: "POST" });
        updateLocalUI(st);
        showToast("Лишние модели удалены");
      } catch (err) {
        showToast(`Ошибка очистки: ${err.message}`);
      }
    });
  }

  document.getElementById("btn-local-delete").addEventListener("click", async () => {
    try {
      const st = await api("/api/local/download/delete", {
        method: "POST",
        body: JSON.stringify({}),
      });
      updateLocalUI(st);
      showToast("Скачанные файлы удалены");
    } catch (err) {
      showToast(`Ошибка удаления: ${err.message}`);
    }
  });

  document.getElementById("btn-local-guide").addEventListener("click", () => openModal("local-guide-modal"));
  document.getElementById("local-guide-close").addEventListener("click", () => closeModal("local-guide-modal"));
  document.getElementById("btn-copy-local-script").addEventListener("click", async () => {
    try {
      const res = await api("/api/local/copy-script", { method: "POST" });
      showToast(res.ok ? "Скрипт установки скопирован" : "Не удалось скопировать скрипт");
    } catch (err) {
      showToast(`Ошибка копирования: ${err.message}`);
    }
  });

  // Settings page
  document.getElementById("btn-pick-folder").addEventListener("click", async () => {
    try {
      const res = await api("/api/native/pick-folder", { method: "POST" });
      if (res.path) {
        appState.config.results_dir = res.path;
        document.getElementById("results-dir-input").value = res.path;
        updateTopbar(false);
      }
    } catch (err) {
      showToast(`Ошибка выбора папки: ${err.message}`);
    }
  });

  document.getElementById("btn-open-folder").addEventListener("click", async () => {
    try {
      const res = await api("/api/native/open-folder", { method: "POST" });
      if (!res.ok) showToast(res.error || "Не удалось открыть папку");
    } catch (err) {
      showToast(`Не удалось открыть папку: ${err.message}`);
    }
  });

  document.getElementById("toggle-autosave").addEventListener("change", async (e) => {
    try {
      const res = await api("/api/settings", {
        method: "POST",
        body: JSON.stringify({ autosave: e.target.checked }),
      });
      if (res.config) appState.config = res.config;
    } catch (err) {
      e.target.checked = !e.target.checked;
      showToast(`Ошибка сохранения: ${err.message}`);
    }
  });

  document.getElementById("toggle-smart-web-refs")?.addEventListener("change", async (e) => {
    try {
      const res = await api("/api/settings", {
        method: "POST",
        body: JSON.stringify({ smart_web_refs: e.target.checked }),
      });
      if (res.config) appState.config = res.config;
      showToast(
        e.target.checked
          ? "Умный поиск людей в интернете включён"
          : "Умный поиск людей в интернете отключён"
      );
    } catch (err) {
      e.target.checked = !e.target.checked;
      showToast(`Ошибка сохранения: ${err.message}`);
    }
  });

  document.querySelectorAll(".theme-pill").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const accent = btn.dataset.accent;
      applyTheme(accent);
      try {
        const res = await api("/api/settings", {
          method: "POST",
          body: JSON.stringify({ accent }),
        });
        if (res.config) appState.config = res.config;
      } catch (err) {
        showToast(`Ошибка сохранения темы: ${err.message}`);
      }
    });
  });

  // Confirm delete single chat modal
  document.getElementById("confirm-delete-chat-cancel")?.addEventListener("click", () => {
    appState.deleteChatId = null;
    closeModal("confirm-delete-chat-modal");
  });
  document.getElementById("confirm-delete-chat-ok")?.addEventListener("click", async () => {
    const cid = appState.deleteChatId;
    appState.deleteChatId = null;
    closeModal("confirm-delete-chat-modal");
    if (!cid) return;
    try {
      const wasActive = appState.activeChatId === cid;
      const data = await api(`/api/chats/${encodeURIComponent(cid)}`, { method: "DELETE" });
      appState.chats = data.chats;
      if (wasActive || !appState.chats.some((c) => c.id === appState.activeChatId)) {
        appState.activeChatId = data.active_chat_id || appState.chats[0]?.id;
      }
      renderHistory();
      renderChatFeed();
      updateHistorySizeUI(data.history_size_bytes);
      showToast("Чат и его папка удалены");
    } catch (err) {
      showToast(`Ошибка удаления: ${err.message}`);
    }
  });

  // About / Updater page controls
  document.getElementById("btn-check-updates")?.addEventListener("click", async () => {
    try {
      const st = await api("/api/updater/check", {
        method: "POST",
        body: JSON.stringify({ auto_download: true }),
      });
      updateUpdaterUI(st);
      if (st.state === "up_to_date") {
        showToast("Установлена актуальная версия");
      } else if (st.state === "downloading") {
        showToast(`Скачивается обновление v${st.latest_version}...`);
      } else if (st.state === "ready") {
        showToast(`Обновление v${st.latest_version} готово к установке`);
      }
    } catch (err) {
      showToast(`Ошибка проверки обновлений: ${err.message}`);
    }
  });

  document.getElementById("btn-download-update")?.addEventListener("click", async () => {
    try {
      const st = await api("/api/updater/download", { method: "POST" });
      updateUpdaterUI(st);
    } catch (err) {
      showToast(`Ошибка скачивания: ${err.message}`);
    }
  });

  document.getElementById("btn-restart-update")?.addEventListener("click", async () => {
    try {
      const res = await api("/api/updater/apply", { method: "POST" });
      if (res && res.ok) {
        showToast("Установка обновления и перезапуск ProGen...");
      } else {
        showToast(res?.error || "Не удалось применить обновление");
      }
    } catch (err) {
      showToast(`Ошибка установки: ${err.message}`);
    }
  });

  // 2-way sync: when user deletes a chat folder in Explorer/Dolphin, reflect it on window focus
  window.addEventListener("focus", syncChatsWithDisk);

  document.getElementById("btn-clear-history").addEventListener("click", () => openModal("confirm-modal"));
  document.getElementById("confirm-cancel").addEventListener("click", () => closeModal("confirm-modal"));
  document.getElementById("confirm-ok").addEventListener("click", async () => {
    if (appState.isGenerating) {
      showToast("Сначала отмени активную генерацию");
      closeModal("confirm-modal");
      return;
    }
    try {
      const snap = await api("/api/history/clear", { method: "POST" });
      appState.chats = snap.chats;
      appState.activeChatId = snap.chats[0]?.id;
      renderHistory();
      renderChatFeed();
      updateHistorySizeUI(snap.history_size_bytes);
      closeModal("confirm-modal");
      showToast("История чатов очищена");
    } catch (err) {
      showToast(`Ошибка очистки: ${err.message}`);
    }
  });

  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver(() => {
      applyResponsiveLayout();
    });
    ro.observe(document.getElementById("app-shell"));
  }
  window.addEventListener("resize", applyResponsiveLayout);

  const sidebarEl = document.getElementById("sidebar");
  const historyEl = document.getElementById("history-panel");
  [sidebarEl, historyEl].forEach((el) => {
    if (!el) return;
    el.addEventListener("transitionend", (e) => {
      if (e.propertyName === "width") requestAnimationFrame(syncAllSliders);
    });
  });
}

async function init() {
  bindEvents();
  applyResponsiveLayout();
  const snap = await api("/api/state");
  const shellEl = document.getElementById("app-shell");
  if (shellEl) {
    shellEl.classList.toggle("native-frame", snap.frameless === false);
  }
  appState.config = snap.config;
  appState.chats = snap.chats;
  appState.activeChatId = snap.chats[0]?.id;
  updateSettingsUI(snap.config, snap.history_size_bytes);
  updateServerUI(snap.server_status);
  if (snap.local_status) updateLocalUI(snap.local_status);
  if (snap.updater) updateUpdaterUI(snap.updater);
  renderHistory();
  renderChatFeed();
  requestAnimationFrame(syncAllSliders);
  if (document.fonts && document.fonts.ready) {
    document.fonts.ready.then(syncAllSliders);
  }

  // Auto-check & auto-download GitHub Releases update on every launch
  api("/api/updater/check", {
    method: "POST",
    body: JSON.stringify({ auto_download: true }),
  })
    .then((st) => {
      updateUpdaterUI(st);
      if (st && st.state === "downloading") {
        showToast(`Найдено обновление v${st.latest_version} — идёт загрузка...`);
      } else if (st && st.state === "ready") {
        showToast(`Обновление v${st.latest_version} готово (вкладка «Сведения»)`);
      }
    })
    .catch(() => {
      // Offline startup — ignore silently
    });

  // Periodic background sync with results folders on disk
  setInterval(syncChatsWithDisk, 8000);

  const isLocalMode = snap.config.backend_mode === "local";
  if (isLocalMode || snap.config.server_url) {
    const seq = ++appState.serverCheckSeq;
    try {
      const status = await api("/api/server/check", {
        method: "POST",
        body: JSON.stringify(
          isLocalMode ? { mode: "local" } : { url: snap.config.server_url }
        ),
      });
      if (seq === appState.serverCheckSeq) {
        updateServerUI(status);
      }
    } catch {
      // Ignore startup server check failures
    }
  }
}

init();
