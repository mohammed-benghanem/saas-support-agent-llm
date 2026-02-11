import { useMemo, useState } from "react";
import "./styles.css";

const EXAMPLES = [
  {
    label: "EN — Locked out",
    ticket_text:
      "Subject: Locked out\n\nHi, I can’t log in since this morning. My 2FA codes are rejected and I’m locked out. I tried Chrome and Edge. Please help ASAP.",
    customer_tier: "pro",
  },
  {
    label: "FR — Facture",
    ticket_text:
      "Objet : Facture\n\nBonjour, je voudrais télécharger la facture de janvier et modifier l’email de facturation. Je suis sur l’offre Pro. Merci.",
    customer_tier: "pro",
  },
  {
    label: "EN — API 401",
    ticket_text:
      "Subject: API 401\n\nOur requests started returning 401 since yesterday. We didn’t change anything. Can you check if our API key was revoked?",
    customer_tier: "pro",
  },
];

function pretty(obj) {
  return JSON.stringify(obj, null, 2);
}

export default function App() {
  const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

  const [ticketText, setTicketText] = useState(EXAMPLES[0].ticket_text);
  const [tier, setTier] = useState("pro");

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  const canSubmit = useMemo(() => ticketText.trim().length >= 10 && !loading, [ticketText, loading]);

  async function analyze() {
    setLoading(true);
    setError("");
    setResult(null);

    try {
      const res = await fetch(`${API_BASE}/analyze-ticket`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ticket_text: ticketText, customer_tier: tier }),
      });

      if (!res.ok) {
        const data = await res.json().catch(() => ({}));
        throw new Error(data.detail || `HTTP ${res.status}`);
      }

      const data = await res.json();
      setResult(data);
    } catch (e) {
      setError(String(e.message || e));
    } finally {
      setLoading(false);
    }
  }

  async function copyReply() {
    if (!result?.reply) return;
    await navigator.clipboard.writeText(result.reply);
  }

  return (
    <div className="page">
      <header className="header">
        <div>
          <h1>SaaS Support Agent</h1>
          <p className="subtitle">Classify a ticket + draft a reply (EN/FR) — FastAPI + QLoRA adapter</p>
        </div>
        <a className="link" href={`${API_BASE}/docs`} target="_blank" rel="noreferrer">
          Open API Docs →
        </a>
      </header>

      <main className="grid">
        <section className="card">
          <div className="cardHeader">
            <h2>Ticket</h2>
            <div className="row">
              <label className="label">
                Tier
                <select value={tier} onChange={(e) => setTier(e.target.value)} className="select">
                  <option value="free">free</option>
                  <option value="pro">pro</option>
                  <option value="enterprise">enterprise</option>
                </select>
              </label>

              <label className="label">
                Examples
                <select
                  className="select"
                  onChange={(e) => {
                    const ex = EXAMPLES[Number(e.target.value)];
                    setTicketText(ex.ticket_text);
                    setTier(ex.customer_tier);
                  }}
                  defaultValue={0}
                >
                  {EXAMPLES.map((ex, idx) => (
                    <option value={idx} key={ex.label}>
                      {ex.label}
                    </option>
                  ))}
                </select>
              </label>
            </div>
          </div>

          <textarea
            className="textarea"
            value={ticketText}
            onChange={(e) => setTicketText(e.target.value)}
            placeholder="Paste a support ticket here..."
          />

          <div className="actions">
            <button className="btn" onClick={analyze} disabled={!canSubmit}>
              {loading ? "Analyzing..." : "Analyze ticket"}
            </button>
            <span className="hint">API: {API_BASE}</span>
          </div>

          {error ? (
            <div className="alert">
              <strong>Error:</strong> {error}
              <div className="alertHint">
                Make sure FastAPI is running and CORS allows <code>http://localhost:5173</code>.
              </div>
            </div>
          ) : null}
        </section>

        <section className="card">
          <div className="cardHeader">
            <h2>Result</h2>
            <div className="row">
              <button className="btnSecondary" onClick={copyReply} disabled={!result?.reply}>
                Copy reply
              </button>
            </div>
          </div>

          {!result && !loading ? (
            <div className="empty">
              <div className="emptyTitle">No result yet</div>
              <div className="emptyText">Submit a ticket to see structured JSON output and a suggested reply.</div>
            </div>
          ) : null}

          {loading ? (
            <div className="loading">
              <div className="spinner" />
              <div>
                <div className="loadingTitle">Running the model…</div>
                <div className="loadingText">On first request it may take longer while the model warms up.</div>
              </div>
            </div>
          ) : null}

          {result ? (
            <>
              <div className="badges">
                <span className="badge">{result.language.toUpperCase()}</span>
                <span className="badge">{result.category}</span>
                <span className="badge">{result.priority}</span>
                <span className="badge">{result.sentiment}</span>
                <span className="badge">conf: {Math.round(result.confidence * 100)}%</span>
              </div>

              <h3 className="h3">Reply</h3>
              <div className="replyBox">{result.reply}</div>

              <h3 className="h3">Missing info</h3>
              {result.missing_info?.length ? (
                <ul className="list">
                  {result.missing_info.map((x, i) => (
                    <li key={i}>{x}</li>
                  ))}
                </ul>
              ) : (
                <div className="muted">None</div>
              )}

              <h3 className="h3">Raw JSON</h3>
              <pre className="pre">{pretty(result)}</pre>
            </>
          ) : null}
        </section>
      </main>

      <footer className="footer">
        <span>Tip: keep FastAPI running with <code>uvicorn backend.main:app --reload</code></span>
      </footer>
    </div>
  );
}
