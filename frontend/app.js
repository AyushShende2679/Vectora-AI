/**
 * Vectora — Frontend Application
 * Handles tab navigation, document upload, semantic search, and the RAG chat UI.
 */

const API = "http://localhost:8000"; // ← change this if your backend runs elsewhere

// ── DOM refs ──────────────────────────────────────────────────────────────────
const $ = id => document.getElementById(id);

// ── Page navigation ───────────────────────────────────────────────────────────
document.querySelectorAll(".nav-tab").forEach(tab => {
  tab.addEventListener("click", () => {
    const page = tab.dataset.page;
    document.querySelectorAll(".nav-tab").forEach(t => t.classList.remove("active"));
    document.querySelectorAll(".page").forEach(p => p.classList.remove("active"));
    tab.classList.add("active");
    $(`page-${page}`).classList.add("active");
    if (page === "upload") loadDocumentList();
  });
});

// ── Dark / Light mode ─────────────────────────────────────────────────────────
const THEME_KEY = "vectora-theme";

const SUN_SVG = `<circle cx="12" cy="12" r="5"></circle><line x1="12" y1="1" x2="12" y2="3"></line><line x1="12" y1="21" x2="12" y2="23"></line><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"></line><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"></line><line x1="1" y1="12" x2="3" y2="12"></line><line x1="21" y1="12" x2="23" y2="12"></line><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"></line><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"></line>`;
const MOON_SVG = `<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path>`;

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  $("themeIcon").innerHTML = theme === "dark" ? SUN_SVG : MOON_SVG;
}

// Restore saved preference on load (default: light)
applyTheme(localStorage.getItem(THEME_KEY) || "light");

$("themeToggle").addEventListener("click", () => {
  const current = document.documentElement.getAttribute("data-theme") || "light";
  const next    = current === "dark" ? "light" : "dark";
  applyTheme(next);
  localStorage.setItem(THEME_KEY, next);
});

// ── Backend health check ──────────────────────────────────────────────────────
async function checkBackend() {
  try {
    const res = await fetch(`${API}/`, { signal: AbortSignal.timeout(3000) });
    if (res.ok) {
      $("statusDot").className  = "status-dot online";
      // Also fetch /info to show active index backend
      try {
        const info = await (await fetch(`${API}/info`, { signal: AbortSignal.timeout(3000) })).json();
        $("statusText").textContent = `API online · ${info.index_backend || ""} index`;
      } catch {
        $("statusText").textContent = "API online";
      }
    } else throw new Error();
  } catch {
    $("statusDot").className  = "status-dot offline";
    $("statusText").textContent = "API offline";
  }
}

checkBackend();
setInterval(checkBackend, 15000);

// ═══════════════════════════════════════════════════════════════════════════════
// SEARCH PAGE
// ═══════════════════════════════════════════════════════════════════════════════

$("searchBtn").addEventListener("click", runSearch);
$("searchInput").addEventListener("keydown", e => { if (e.key === "Enter") runSearch(); });

async function runSearch() {
  const query = $("searchInput").value.trim();
  if (!query) return;

  const topK    = parseInt($("searchTopK").value, 10);
  const btn     = $("searchBtn");
  const results = $("searchResults");

  btn.disabled   = true;
  btn.textContent = "Searching…";
  results.innerHTML = `<div class="no-results" style="padding:2rem;color:var(--text-faint)">Finding similar chunks…</div>`;

  try {
    const data = await postJSON("/search", { query, top_k: topK });

    if (!data.results || data.results.length === 0) {
      results.innerHTML = `<div class="no-results">No matching results found locally or on the web.</div>`;
      return;
    }

    // Show a toast when results came from the web
    if (data.source === "web") {
      toast("No local match — fetched from web & saved to library 🌐", "info");
    }

    results.innerHTML = data.results.map((r, i) => {
      const isWeb   = r.metadata?.source === "web";
      const srcBadge = isWeb
        ? `<span class="result-chunk-tag" style="background:rgba(80,140,255,0.15);color:#6fa8ff;">🌐 Web</span>`
        : `<span class="result-chunk-tag">Chunk ${(r.metadata?.chunk_index ?? i) + 1} · ID: ${r.id.slice(0,8)}</span>`;
      const urlLink = isWeb && r.metadata?.url
        ? `<a href="${escapeHtml(r.metadata.url)}" target="_blank" rel="noopener"
             style="font-size:.75rem;color:#6fa8ff;display:block;margin-top:.4rem;word-break:break-all;"
           >${escapeHtml(r.metadata.url)}</a>`
        : "";
      const score = `<span class="result-score">${isWeb ? "🌐 " : ""}Score: ${(r.score * 100).toFixed(1)}%</span>`;
      return `
        <div class="result-card">
          <div class="result-meta">
            <span class="result-title">${escapeHtml(r.metadata?.title || "Document")}</span>
            ${score}
          </div>
          <div class="result-text">${escapeHtml(r.text)}</div>
          ${srcBadge}${urlLink}
        </div>`;
    }).join("");

  } catch (err) {
    results.innerHTML = `<div class="no-results">Error: ${escapeHtml(err.message)}</div>`;
    toast("Search failed — is the backend running?", "error");
  } finally {
    btn.disabled    = false;
    btn.textContent = "Search →";
  }
}


// ═══════════════════════════════════════════════════════════════════════════════
// UPLOAD PAGE
// ═══════════════════════════════════════════════════════════════════════════════

// Character counter
$("docContent").addEventListener("input", () => {
  const len = $("docContent").value.length;
  $("charCount").textContent = `${len.toLocaleString()} character${len !== 1 ? "s" : ""}`;
});

$("uploadBtn").addEventListener("click", uploadDocument);
$("refreshDocsBtn").addEventListener("click", loadDocumentList);
$("clearDocsBtn").addEventListener("click", async () => {
  if (!confirm("Clear all stored documents? This cannot be undone.")) return;
  try {
    await fetch(`${API}/documents`, { method: "DELETE" });
    toast("All documents cleared", "success");
    loadDocumentList();
  } catch { toast("Failed to clear documents", "error"); }
});

async function uploadDocument() {
  const title   = $("docTitle").value.trim() || "Untitled";
  const content = $("docContent").value.trim();

  if (!content) { toast("Please enter some document content", "error"); return; }

  const btn      = $("uploadBtn");
  const progress = $("uploadProgress");
  const fill     = $("progressFill");
  const label    = $("progressLabel");

  btn.disabled  = true;
  btn.textContent = "Uploading…";
  progress.classList.remove("hidden");
  fill.style.width  = "20%";
  label.textContent = "Splitting into chunks…";

  // Simulate progress stages while the real request runs
  const progressStages = [
    [40, "Generating embeddings…"],
    [70, "Storing vectors…"],
    [90, "Finalising…"],
  ];
  let stage = 0;
  const progressInterval = setInterval(() => {
    if (stage < progressStages.length) {
      fill.style.width  = progressStages[stage][0] + "%";
      label.textContent = progressStages[stage][1];
      stage++;
    }
  }, 600);

  try {
    const data = await postJSON("/insert", { text: content, title });
    clearInterval(progressInterval);
    fill.style.width  = "100%";
    label.textContent = `✓ Stored ${data.chunks_stored} chunks`;
    toast(`"${title}" embedded — ${data.chunks_stored} chunks stored`, "success");

    // Reset form after short delay
    setTimeout(() => {
      $("docTitle").value    = "";
      $("docContent").value  = "";
      $("charCount").textContent = "0 characters";
      progress.classList.add("hidden");
      fill.style.width = "0%";
      loadDocumentList();
    }, 1800);

  } catch (err) {
    clearInterval(progressInterval);
    fill.style.width  = "100%";
    fill.style.background = "#e05252";
    label.textContent = `Error: ${err.message}`;
    toast("Upload failed — " + err.message, "error");
    setTimeout(() => {
      progress.classList.add("hidden");
      fill.style.background = "var(--coral)";
      fill.style.width = "0%";
    }, 3000);
  } finally {
    btn.disabled    = false;
    btn.textContent = "Embed & Store →";
  }
}

async function loadDocumentList() {
  const list = $("docList");
  list.innerHTML = `<div class="empty-state">Loading…</div>`;

  try {
    const res  = await fetch(`${API}/documents`);
    const data = await res.json();
    const docs  = data.documents || [];

    $("docCount").textContent = `${docs.length} chunk${docs.length !== 1 ? "s" : ""} stored`;

    if (docs.length === 0) {
      list.innerHTML = `<div class="empty-state">No documents yet. Upload your first document →</div>`;
      return;
    }

    list.innerHTML = docs.map(d => `
      <div class="doc-item">
        <div class="doc-item-title">${escapeHtml(d.metadata?.title || "Untitled")} <span style="font-weight:400;color:rgba(250,249,245,0.35)">· chunk ${(d.metadata?.chunk_index ?? 0) + 1}</span></div>
        <div class="doc-item-preview">${escapeHtml(d.text)}</div>
      </div>
    `).join("");

  } catch {
    list.innerHTML = `<div class="empty-state">Could not load documents — is the backend running?</div>`;
  }
}

// ═══════════════════════════════════════════════════════════════════════════════
// ASK AI PAGE (Chat / RAG)
// ═══════════════════════════════════════════════════════════════════════════════

$("askBtn").addEventListener("click", sendMessage);
$("askInput").addEventListener("keydown", e => { if (e.key === "Enter") sendMessage(); });

async function sendMessage() {
  const input    = $("askInput");
  const question = input.value.trim();
  if (!question) return;

  input.value = "";
  $("askBtn").disabled = true;

  const messages = $("chatMessages");

  // Remove welcome card on first message
  const welcome = messages.querySelector(".chat-welcome");
  if (welcome) welcome.remove();

  // Append user bubble
  appendBubble(messages, "user", question);
  scrollToBottom(messages);

  // Show typing indicator
  const typingId = "typing-" + Date.now();
  messages.insertAdjacentHTML("beforeend", `
    <div class="chat-msg ai" id="${typingId}">
      <span class="bubble-label">Vectora</span>
      <div class="typing-bubble">
        <div class="typing-dot"></div>
        <div class="typing-dot"></div>
        <div class="typing-dot"></div>
      </div>
    </div>
  `);
  scrollToBottom(messages);

  try {
    const data = await postJSON("/ask", { question, top_k: 5 });

    // Remove typing indicator
    document.getElementById(typingId)?.remove();

    // Append AI answer
    appendBubble(messages, "ai", data.answer, data.sources || []);
    scrollToBottom(messages);

  } catch (err) {
    document.getElementById(typingId)?.remove();
    appendBubble(messages, "ai", `Sorry, something went wrong: ${err.message}`);
    toast("Ask failed — " + err.message, "error");
  } finally {
    $("askBtn").disabled = false;
    input.focus();
  }
}

function appendBubble(container, role, text, sources = []) {
  const id   = "msg-" + Date.now();
  const label = role === "user" ? "You" : "Vectora";

  let sourcesHTML = "";
  if (sources.length > 0) {
    const chips = sources.map(s => `
      <div class="source-chip">
        <span class="source-score">${(s.score * 100).toFixed(0)}% match</span> — ${escapeHtml(s.metadata?.title || "Document")} · ${escapeHtml(s.text.slice(0, 120))}…
      </div>
    `).join("");

    sourcesHTML = `
      <button class="sources-toggle" onclick="toggleSources('${id}-sources')">
        ▸ ${sources.length} source${sources.length > 1 ? "s" : ""} used
      </button>
      <div class="sources-list" id="${id}-sources">${chips}</div>
    `;
  }

  container.insertAdjacentHTML("beforeend", `
    <div class="chat-msg ${role}" id="${id}">
      <span class="bubble-label">${label}</span>
      <div class="bubble">${escapeHtml(text)}</div>
      ${sourcesHTML}
    </div>
  `);
}

function toggleSources(id) {
  const list   = document.getElementById(id);
  const btn    = list?.previousElementSibling;
  const isOpen = list?.classList.toggle("open");
  if (btn) btn.textContent = btn.textContent.replace(/[▸▾]/, isOpen ? "▾" : "▸");
}

function scrollToBottom(el) {
  el.scrollTop = el.scrollHeight;
}

// ═══════════════════════════════════════════════════════════════════════════════
// UTILITIES
// ═══════════════════════════════════════════════════════════════════════════════

async function postJSON(path, body) {
  const res = await fetch(`${API}${path}`, {
    method:  "POST",
    headers: { "Content-Type": "application/json" },
    body:    JSON.stringify(body),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || res.statusText);
  }
  return res.json();
}

function escapeHtml(str = "") {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

let toastTimer;
function toast(msg, type = "info") {
  const el = $("toast");
  el.textContent  = msg;
  el.className    = `toast ${type}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.classList.add("hidden"); }, 3500);
}
