const BACKEND_BASE =
  window.location.protocol.startsWith("http") && window.location.host
    ? window.location.origin
    : "http://127.0.0.1:8000";

const API_INFO = {
  OpenAI: { color: "#00d4ff" },
  Stripe: { color: "#635bff" },
  AWS: { color: "#ff9900" },
  GitHub: { color: "#e2e8f0" },
  Twilio: { color: "#f22f46" },
  Supabase: { color: "#10b981" },
};

function activeNav(page) {
  document.querySelectorAll(".nav-link").forEach((el) => {
    el.classList.toggle("active", el.dataset.page === page);
  });
}

function getCurrentApi() {
  return localStorage.getItem("selected_api") || "OpenAI";
}

function setCurrentApi(name) {
  localStorage.setItem("selected_api", name);
}

function getLang() {
  return localStorage.getItem("lang") || "Python";
}

function setLang(value) {
  localStorage.setItem("lang", value);
}

function getFormat() {
  return localStorage.getItem("format") || "Code + Explanation";
}

function setFormat(value) {
  localStorage.setItem("format", value);
}

function escapeHtml(t) {
  return t
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function formatResponse(text) {
  const parts = text.split(/```(\w+)?\n?([\s\S]*?)```/g);
  let html = "";
  for (let i = 0; i < parts.length; i++) {
    if (i % 3 === 0 && parts[i].trim()) {
      html += "<p>" + escapeHtml(parts[i].trim()).replace(/\n/g, "</p><p>") + "</p>";
    } else if (i % 3 === 2) {
      const code = parts[i];
      html += `<pre class="code-block"><code>${escapeHtml(code.trim())}</code></pre>`;
    }
  }
  return html || "<p>" + escapeHtml(text) + "</p>";
}

async function postJson(path, payload) {
  const resp = await fetch(`${BACKEND_BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) {
    const body = await resp.text();
    throw new Error(body || "Request failed");
  }
  return resp.json();
}
