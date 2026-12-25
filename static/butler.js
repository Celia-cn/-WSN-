let chats = [];
let currentId = "";
let sending = false;
const LAST_CHAT_KEY = "butler_last_chat";

const listEl = document.getElementById("chat-list");
const threadEl = document.getElementById("chat-thread");
const titleEl = document.getElementById("chat-title");
const EMPTY_HTML =
  '<div class="butler-empty">你好，我是西小风智慧管家。可以问我适不适合出门、要不要戴口罩，或未来几天空气怎么样。</div>';
const formEl = document.getElementById("chat-form");
const inputEl = document.getElementById("chat-input");
const sendEl = document.getElementById("chat-send");
const newEl = document.getElementById("chat-new");

function esc(text) {
  return String(text || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function renderList() {
  if (!listEl) return;
  if (!chats.length) {
    listEl.innerHTML = `<p class="butler-list-empty">暂无对话记录</p>`;
    return;
  }
  listEl.innerHTML = chats
    .map(
      (c) =>
        `<div class="butler-chat-row${c.id === currentId ? " active" : ""}">
          <button type="button" class="butler-chat-item" data-id="${c.id}">${esc(c.title || "新对话")}</button>
          <button type="button" class="butler-chat-del" data-del="${c.id}" title="删除对话">删除</button>
        </div>`
    )
    .join("");
  listEl.querySelectorAll(".butler-chat-item").forEach((btn) => {
    btn.addEventListener("click", () => openChat(btn.dataset.id));
  });
  listEl.querySelectorAll(".butler-chat-del").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      deleteChat(btn.dataset.del);
    });
  });
}

function plainText(text) {
  return String(text || "")
    .replace(/\*\*(.+?)\*\*/g, "$1")
    .replace(/__(.+?)__/g, "$1")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/^#{1,6}\s+/gm, "")
    .replace(/^\s*[-*+]\s+/gm, "")
    .replace(/(^|[^\w*])\*([^*\n]+)\*(?!\*)/g, "$1$2");
}

function bubbleHtml(role, content) {
  const body = role === "assistant" ? plainText(content) : content;
  return `<article class="bubble bubble-${role}"><p>${esc(body).replace(/\n/g, "<br>")}</p></article>`;
}

function thinkingHtml() {
  return `<article class="bubble bubble-assistant bubble-thinking" id="butler-thinking" aria-live="polite">
    <p class="thinking-row"><span class="thinking-spin" aria-hidden="true"></span><span>正在思考</span></p>
  </article>`;
}

function renderThread(messages) {
  if (!threadEl) return;
  const rows = messages || [];
  if (!rows.length) {
    threadEl.innerHTML = EMPTY_HTML;
    return;
  }
  threadEl.innerHTML = rows.map((m) => bubbleHtml(m.role, m.content)).join("");
  threadEl.scrollTop = threadEl.scrollHeight;
}

function showPending(text) {
  if (!threadEl) return;
  const empty = threadEl.querySelector(".butler-empty");
  if (empty) empty.remove();
  threadEl.insertAdjacentHTML("beforeend", bubbleHtml("user", text) + thinkingHtml());
  threadEl.scrollTop = threadEl.scrollHeight;
}

function clearThinking() {
  const think = document.getElementById("butler-thinking");
  if (think) think.remove();
}

async function api(url, opts) {
  const r = await fetch(url, opts);
  if (r.status === 401) {
    window.location.href = "/login";
    throw new Error("未登录");
  }
  const data = await r.json();
  if (!r.ok) throw new Error(data.detail || "请求失败");
  return data;
}

function rememberChat(id) {
  currentId = id || "";
  try {
    if (currentId) localStorage.setItem(LAST_CHAT_KEY, currentId);
    else localStorage.removeItem(LAST_CHAT_KEY);
  } catch (_err) {
    /* ignore quota / private mode */
  }
}

function applyPayload(data) {
  if (data.chats) chats = data.chats;
  if (data.chat) {
    rememberChat(data.chat.id);
    if (titleEl) titleEl.textContent = data.chat.title || "新对话";
    renderThread(data.chat.messages || []);
  }
  renderList();
}

async function loadList() {
  const data = await api("/api/chats");
  chats = data.chats || [];
  renderList();
  if (chats.length) {
    let last = "";
    try {
      last = localStorage.getItem(LAST_CHAT_KEY) || "";
    } catch (_err) {
      last = "";
    }
    const pick = chats.some((c) => c.id === last) ? last : chats[0].id;
    await openChat(pick);
  } else {
    rememberChat("");
    if (titleEl) titleEl.textContent = "新对话";
    renderThread([]);
  }
}

async function createChat(opts = {}) {
  const data = await api("/api/chats", { method: "POST" });
  if (opts.keepThread) {
    if (data.chats) chats = data.chats;
    if (data.chat) {
      rememberChat(data.chat.id);
      if (titleEl) titleEl.textContent = data.chat.title || "新对话";
    }
    renderList();
    return data;
  }
  applyPayload(data);
  if (inputEl) inputEl.focus();
}

async function openChat(id) {
  if (!id) return;
  const data = await api(`/api/chats/${id}`);
  applyPayload(data);
}

async function deleteChat(id) {
  if (!id) return;
  if (!confirm("确定删除这条对话记录？删除后无法恢复。")) return;
  const data = await api(`/api/chats/${id}`, { method: "DELETE" });
  chats = data.chats || [];
  if (currentId === id) {
    if (chats.length) await openChat(chats[0].id);
    else {
      rememberChat("");
      if (titleEl) titleEl.textContent = "新对话";
      renderThread([]);
      renderList();
    }
  } else {
    renderList();
  }
}

async function sendMessage(text) {
  if (sending) return;
  sending = true;
  if (sendEl) {
    sendEl.disabled = true;
    sendEl.textContent = "思考中";
  }
  showPending(text);
  try {
    if (!currentId) await createChat({ keepThread: true });
    const data = await api(`/api/chats/${currentId}/messages`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content: text }),
    });
    applyPayload(data);
  } catch (err) {
    clearThinking();
    throw err;
  } finally {
    sending = false;
    if (sendEl) {
      sendEl.disabled = false;
      sendEl.textContent = "发送";
    }
  }
}

if (newEl) newEl.addEventListener("click", () => createChat().catch((err) => alert(err.message)));
if (formEl) {
  formEl.addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = (inputEl.value || "").trim();
    if (!text) return;
    inputEl.value = "";
    try {
      await sendMessage(text);
    } catch (err) {
      alert(err.message || "发送失败");
    }
  });
}
if (inputEl) {
  inputEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      formEl.requestSubmit();
    }
  });
}

loadList().catch((err) => {
  if (threadEl) threadEl.innerHTML = `<p class="butler-list-empty">${esc(err.message)}</p>`;
});
