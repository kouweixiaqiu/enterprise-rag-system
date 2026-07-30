const documentsNode = document.querySelector("#documents");
const uploadMessage = document.querySelector("#upload-message");
const queryMessage = document.querySelector("#query-message");

async function api(url, options = {}) {
  const response = await fetch(url, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error?.message || `Request failed (${response.status})`);
  return body;
}

function message(node, text, kind = "") {
  node.textContent = text;
  node.className = `message ${kind}`;
}

async function loadStatus() {
  try {
    const status = await api("/api/v1/system/status");
    document.querySelector("#service-status").textContent =
      `Database ${status.database}; corpus ${status.corpus}.`;
  } catch (error) {
    document.querySelector("#service-status").textContent = error.message;
  }
}

async function loadDocuments() {
  try {
    const documents = await api("/api/v1/documents");
    documentsNode.innerHTML = documents.length ? "" : "<p>No documents uploaded yet.</p>";
    for (const doc of documents) {
      const row = document.createElement("div");
      row.className = "document";
      const retry = doc.status === "failed"
        ? `<button data-retry="${doc.id}">Retry</button>` : "";
      const remove = doc.status === "ready"
        ? `<button data-delete="${doc.id}">Delete</button>` : "";
      row.innerHTML = `<div><strong></strong><small class="${doc.status}"></small></div>${retry}${remove}`;
      row.querySelector("strong").textContent = doc.original_filename;
      row.querySelector("small").textContent =
        `${doc.status}${doc.error_message ? ` — ${doc.error_message}` : ""}`;
      documentsNode.appendChild(row);
    }
  } catch (error) {
    documentsNode.textContent = error.message;
  }
}

document.querySelector("#upload-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = event.currentTarget.querySelector("button");
  button.disabled = true;
  try {
    const data = new FormData();
    data.append("file", document.querySelector("#file").files[0]);
    await api("/api/v1/documents", { method: "POST", body: data });
    message(uploadMessage, "Upload accepted; parsing and indexing are running.", "success");
    event.currentTarget.reset();
    await loadDocuments();
  } catch (error) {
    message(uploadMessage, error.message, "error");
  } finally {
    button.disabled = false;
  }
});

documentsNode.addEventListener("click", async (event) => {
  const retryId = event.target.dataset.retry;
  const deleteId = event.target.dataset.delete;
  try {
    if (retryId) await api(`/api/v1/documents/${retryId}/retry`, { method: "POST" });
    if (deleteId && confirm("Delete this document from the knowledge base?")) {
      await api(`/api/v1/documents/${deleteId}`, { method: "DELETE" });
    }
    await loadDocuments();
  } catch (error) {
    message(uploadMessage, error.message, "error");
  }
});

document.querySelector("#query-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = event.currentTarget.querySelector("button");
  const answer = document.querySelector("#answer");
  button.disabled = true;
  answer.hidden = true;
  try {
    const result = await api("/api/v1/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: document.querySelector("#question").value }),
    });
    document.querySelector("#answer-text").textContent = result.answer;
    const citations = document.querySelector("#citations");
    citations.innerHTML = "";
    for (const source of result.citations) {
      const item = document.createElement("div");
      item.className = "citation";
      item.innerHTML = `<strong></strong><details><summary>View source passage</summary><pre></pre></details>`;
      item.querySelector("strong").textContent =
        `${source.source_id} · ${source.original_filename} · characters ${source.start_char}–${source.end_char}`;
      item.querySelector("pre").textContent = source.text;
      citations.appendChild(item);
    }
    answer.hidden = false;
    message(queryMessage, result.insufficient_context ? "The sources were insufficient for a complete answer." : "", "");
  } catch (error) {
    message(queryMessage, error.message, "error");
  } finally {
    button.disabled = false;
  }
});

loadStatus();
loadDocuments();
setInterval(() => { loadStatus(); loadDocuments(); }, 2500);
