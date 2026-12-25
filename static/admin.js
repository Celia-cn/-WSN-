function esc(text) {
  return String(text || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

async function adminApi(url, opts) {
  const r = await fetch(url, opts);
  if (r.status === 401) {
    window.location.href = "/login";
    throw new Error("未登录");
  }
  if (r.status === 403) {
    window.location.href = "/";
    throw new Error("需要管理员权限");
  }
  const data = await r.json();
  if (!r.ok) throw new Error(data.detail || "请求失败");
  return data;
}

function setMsg(id, text, ok) {
  const el = document.getElementById(id);
  if (!el) return;
  el.style.color = ok ? "#059669" : "#ef4444";
  el.textContent = text || "";
}

document.querySelectorAll(".admin-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".admin-tab").forEach((b) => b.classList.toggle("active", b === btn));
    document.querySelectorAll(".admin-pane").forEach((p) => p.classList.add("hidden"));
    const pane = document.getElementById(`pane-${btn.dataset.tab}`);
    if (pane) pane.classList.remove("hidden");
  });
});

let allWords = [];
let allDocs = [];

function filterQuery(id) {
  return (document.getElementById(id)?.value || "").trim().toLowerCase();
}

function setCount(id, shown, total, q) {
  const el = document.getElementById(id);
  if (!el) return;
  el.textContent = q ? `筛选 ${shown} / ${total}` : `共 ${total} 条`;
}

function setWords(words) {
  allWords = words || [];
  paintWords();
}

function paintWords() {
  const q = filterQuery("blocked-filter");
  const words = q
    ? allWords.filter((w) => String(w.word || "").toLowerCase().includes(q))
    : allWords;
  setCount("blocked-count", words.length, allWords.length, q);
  renderWords(words, Boolean(q));
}

function renderWords(words, filtered) {
  const box = document.getElementById("blocked-list");
  if (!box) return;
  if (!(words || []).length) {
    box.classList.remove("admin-word-grid");
    box.innerHTML = filtered
      ? `<p class="empty-hint">没有匹配的屏蔽词。</p>`
      : `<p class="empty-hint">还没有屏蔽词。添加后，智慧管家遇到这些词会拒绝回答。</p>`;
    return;
  }
  box.classList.add("admin-word-grid");
  box.innerHTML = words
    .map(
      (w) =>
        `<div class="admin-chip" data-id="${esc(w.id)}">
          <span class="admin-chip-word">${esc(w.word)}</span>
          <input class="admin-chip-input" maxlength="32" hidden value="${esc(w.word)}" />
          <button type="button" class="admin-chip-btn" data-edit="${esc(w.id)}">编辑</button>
          <button type="button" class="admin-chip-btn" data-save="${esc(w.id)}" hidden>保存</button>
          <button type="button" class="admin-chip-btn" data-cancel="${esc(w.id)}" hidden>取消</button>
          <button type="button" class="admin-chip-btn admin-chip-del" data-del="${esc(w.id)}">删除</button>
        </div>`
    )
    .join("");

  const chipOf = (id) => box.querySelector(`.admin-chip[data-id="${id}"]`);

  function setEditing(id, on) {
    const chip = chipOf(id);
    if (!chip) return;
    chip.classList.toggle("is-editing", on);
    chip.querySelector(".admin-chip-word").hidden = on;
    chip.querySelector(".admin-chip-input").hidden = !on;
    chip.querySelector("[data-edit]").hidden = on;
    chip.querySelector("[data-save]").hidden = !on;
    chip.querySelector("[data-cancel]").hidden = !on;
    chip.querySelector("[data-del]").hidden = on;
    if (on) {
      const input = chip.querySelector(".admin-chip-input");
      input.value = chip.querySelector(".admin-chip-word").textContent;
      input.focus();
      input.select();
    }
  }

  box.querySelectorAll("button[data-edit]").forEach((btn) => {
    btn.addEventListener("click", () => setEditing(btn.dataset.edit, true));
  });
  box.querySelectorAll("button[data-cancel]").forEach((btn) => {
    btn.addEventListener("click", () => setEditing(btn.dataset.cancel, false));
  });
  box.querySelectorAll("button[data-save]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const chip = chipOf(btn.dataset.save);
      const word = (chip?.querySelector(".admin-chip-input")?.value || "").trim();
      try {
        const data = await adminApi(`/api/admin/blocked/${btn.dataset.save}`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ word }),
        });
        setWords(data.words);
        setMsg("blocked-msg", "已更新", true);
      } catch (err) {
        setMsg("blocked-msg", err.message);
      }
    });
  });
  box.querySelectorAll(".admin-chip-input").forEach((input) => {
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        input.closest(".admin-chip")?.querySelector("[data-save]")?.click();
      }
      if (e.key === "Escape") {
        input.closest(".admin-chip")?.querySelector("[data-cancel]")?.click();
      }
    });
  });
  box.querySelectorAll("button[data-del]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        const data = await adminApi(`/api/admin/blocked/${btn.dataset.del}`, { method: "DELETE" });
        setWords(data.words);
        setMsg("blocked-msg", "已删除", true);
      } catch (err) {
        setMsg("blocked-msg", err.message);
      }
    });
  });
}

async function loadWords() {
  const data = await adminApi("/api/admin/blocked");
  setWords(data.words);
}

document.getElementById("blocked-filter")?.addEventListener("input", paintWords);

const blockedForm = document.getElementById("blocked-form");
if (blockedForm) {
  blockedForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const input = document.getElementById("blocked-word");
    const word = (input.value || "").trim();
    try {
      const data = await adminApi("/api/admin/blocked", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ word }),
      });
      input.value = "";
      setWords(data.words);
      setMsg("blocked-msg", "已添加", true);
    } catch (err) {
      setMsg("blocked-msg", err.message);
    }
  });
}

function fillRagForm(doc) {
  document.getElementById("rag-id").value = doc?.id || "";
  document.getElementById("rag-title").value = doc?.title || "";
  document.getElementById("rag-content").value = doc?.content || "";
}

function setDocs(docs) {
  allDocs = docs || [];
  paintDocs();
}

function paintDocs() {
  const q = filterQuery("rag-filter");
  const docs = q
    ? allDocs.filter((d) => `${d.title || ""} ${d.content || ""}`.toLowerCase().includes(q))
    : allDocs;
  setCount("rag-count", docs.length, allDocs.length, q);
  renderDocs(docs, Boolean(q));
}

function renderDocs(docs, filtered) {
  const box = document.getElementById("rag-list");
  if (!box) return;
  if (!(docs || []).length) {
    box.innerHTML = filtered
      ? `<p class="empty-hint">没有匹配的知识条目。</p>`
      : `<p class="empty-hint">知识库为空。保存条目后，智慧管家会按问题检索相关内容。</p>`;
    return;
  }
  box.innerHTML = docs
    .map(
      (d) =>
        `<article class="admin-doc"><div><strong>${esc(d.title)}</strong><p>${esc((d.content || "").slice(0, 120))}${(d.content || "").length > 120 ? "…" : ""}</p></div><div class="admin-doc-actions"><button type="button" data-edit="${d.id}">编辑</button><button type="button" data-del="${d.id}">删除</button></div></article>`
    )
    .join("");
  box.querySelectorAll("button[data-edit]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const doc = allDocs.find((d) => d.id === btn.dataset.edit);
      fillRagForm(doc);
    });
  });
  box.querySelectorAll("button[data-del]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!confirm("确定删除这条知识？")) return;
      try {
        const data = await adminApi(`/api/admin/rag/${btn.dataset.del}`, { method: "DELETE" });
        setDocs(data.docs);
        setMsg("rag-msg", "已删除", true);
      } catch (err) {
        setMsg("rag-msg", err.message);
      }
    });
  });
}

async function loadDocs() {
  const data = await adminApi("/api/admin/rag");
  setDocs(data.docs);
}

document.getElementById("rag-filter")?.addEventListener("input", paintDocs);

const ragForm = document.getElementById("rag-form");
if (ragForm) {
  ragForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const id = document.getElementById("rag-id").value;
    const body = {
      title: document.getElementById("rag-title").value,
      content: document.getElementById("rag-content").value,
    };
    try {
      const data = await adminApi(id ? `/api/admin/rag/${id}` : "/api/admin/rag", {
        method: id ? "PUT" : "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      fillRagForm(null);
      setDocs(data.docs);
      setMsg("rag-msg", "已保存", true);
    } catch (err) {
      setMsg("rag-msg", err.message);
    }
  });
}
const ragReset = document.getElementById("rag-reset");
if (ragReset) ragReset.addEventListener("click", () => fillRagForm(null));

Promise.all([loadWords(), loadDocs()]).catch((err) => {
  setMsg("blocked-msg", err.message);
  setMsg("rag-msg", err.message);
});
