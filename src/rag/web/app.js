import { marked } from "./vendor/marked.esm.js";
import DOMPurify from "./vendor/purify.es.mjs";

// ---------------------------------------------------------------------------
// Small DOM helpers
// ---------------------------------------------------------------------------
const $ = (sel, el = document) => el.querySelector(sel);

/** h("div", {class: "x", onclick: fn}, child, "text", ...) */
function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k === "style") el.style.cssText = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c == null || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

const svgNS = "http://www.w3.org/2000/svg";
function s(tag, attrs = {}, ...children) {
  const el = document.createElementNS(svgNS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null) el.setAttribute(k, v);
  for (const c of children) el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return el;
}

const fmtMs = (ms) => (ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`);
const fmtNum = (n) => (n ?? 0).toLocaleString();
const fmtUsd = (x) => `$${(x ?? 0).toFixed(x < 0.01 ? 4 : 3)}`;
const esc = (t) => t.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const reEsc = (t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const json = (v) => JSON.stringify(v, null, 2);
const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { v == null ? localStorage.removeItem(k) : localStorage.setItem(k, v); } catch { /* storage unavailable */ } },
};
/** A collapsible block of pretty-printed JSON or text. */
function rawBlock(summary, value, open = false) {
  const text = typeof value === "string" ? value : json(value);
  return h("details", { class: "raw-block", open }, h("summary", {}, summary), h("pre", { class: "raw" }, text));
}

const FAMILIES = {
  keyword: { label: "Keyword", desc: "BM25 over passages" },
  vector: { label: "Vector", desc: "cosine similarity" },
  hybrid: { label: "Hybrid", desc: "BM25 + vector, RRF" },
  graph: { label: "Graph", desc: "concept graph from indexes" },
  structure: { label: "Structure", desc: "library as a filesystem" },
  web: { label: "Web", desc: "DuckDuckGo + page reader, BM25" },
  mcp: { label: "MCP", desc: "external MCP servers (Settings)" },
};

// ---------------------------------------------------------------------------
// App state
// ---------------------------------------------------------------------------
const state = { info: null, user: null, conversationId: null, busy: false, abort: null, bookBySlug: {}, bookByKey: [] };

/** Error text / code from an API body whose `detail` may be a string or {code, message, …}. */
const errText = (data, status) => {
  const d = data?.detail;
  if (typeof d === "string") return d;
  if (d?.message) return d.message;
  return `HTTP ${status}`;
};
const errCodeOf = (data) => (typeof data?.detail === "object" ? data.detail.code : undefined);
const fmtReset = (ts) => ts ? `${new Date(ts * 1000).toISOString().slice(11, 16)} UTC` : "";
// Compact token counts: 950, 7.2k, 184k, 1.2M.
const fmtTokens = (n) => {
  n = Math.max(0, Math.round(n || 0));
  if (n < 1000) return String(n);
  if (n < 10000) return `${(n / 1000).toFixed(1).replace(/\.0$/, "")}k`;
  if (n < 1e6) return `${Math.round(n / 1000)}k`;
  return `${(n / 1e6).toFixed(1).replace(/\.0$/, "")}M`;
};
// Today's token budget as one line; null limit (0) means no daily limit.
const usageLine = (u) => !u ? ""
  : u.remaining == null ? `No daily token limit · ${fmtTokens(u.used)} used today`
  : u.remaining === 0 ? `Daily token limit reached (${fmtTokens(u.limit)}) · resets ${fmtReset(u.resets_at)}`
  : `${fmtTokens(u.remaining)} of ${fmtTokens(u.limit)} tokens left today · resets ${fmtReset(u.resets_at)}`;
// A thin bar of the budget left: full at the start of the day, empty when spent.
const usageMeter = (u) => {
  if (!u || u.remaining == null || !u.limit) return null;
  const pct = Math.max(0, Math.min(100, (u.remaining / u.limit) * 100));
  return h("span", { class: `quota-meter${pct <= 10 ? " low" : ""}`, role: "meter", "aria-label": "Tokens left today",
    "aria-valuemin": "0", "aria-valuemax": String(u.limit), "aria-valuenow": String(u.remaining) },
    h("span", { class: "quota-fill", style: `width:${pct.toFixed(1)}%` }));
};
// An account's own books: storage used out of its quota.
const fmtSize = (n) => !n ? "0 MB" : n >= 10 * 1048576 ? `${Math.round(n / 1048576)} MB`
  : n >= 1048576 ? `${(n / 1048576).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1024))} KB`;
const storageLine = (m) => [`${fmtSize(m.used)} of ${fmtSize(m.limit)}`,
  m.books_limit ? `${m.books} of ${m.books_limit} books` : `${m.books} book${m.books === 1 ? "" : "s"}`,
  m.tokens_limit ? `${fmtTokens(m.tokens)} of ${fmtTokens(m.tokens_limit)} tokens` : null].filter(Boolean).join(" · ");
/** One meter for three limits (storage, books, text): it shows whichever is closest to full. */
const storageMeter = (m) => {
  if (!m) return null;
  const parts = [[m.used, m.limit], [m.books, m.books_limit], [m.tokens, m.tokens_limit]].filter(([, max]) => max);
  if (!parts.length) return null;
  const pct = Math.max(0, Math.min(100, Math.max(...parts.map(([used, max]) => (used / max) * 100))));
  return h("span", { class: `quota-meter${pct >= 90 ? " low" : ""}`, role: "meter", "aria-label": "How full your books are",
    "aria-valuemin": "0", "aria-valuemax": "100", "aria-valuenow": pct.toFixed(0), title: storageLine(m) },
    h("span", { class: "quota-fill", style: `width:${pct.toFixed(1)}%` }));
};
/** A signed-in, enabled account in public mode may add books of its own (private to it). */
const canAddOwn = () => !!state.info?.my_books && !state.info?.admin && state.user?.status !== "disabled";
/** The administrator opens any PDF; an account opens its own. */
const canOpenPdf = (slug) => !!state.info?.admin || !!state.bookBySlug?.[slug]?.mine;
const thread = $("#thread");
const scroller = $("#scroller");
const input = $("#input");
const sendBtn = $("#send");
const expandAll = $("#expand-all");

const normKey = (t) => t.toLowerCase().replace(/[’']/g, "").replace(/[^a-z0-9]+/g, " ").trim();

function bookSlugForTitle(title) {
  const k = normKey(title);
  const exact = state.bookByKey.find(([key]) => key === k);
  if (exact) return exact[1];
  const partial = state.bookByKey.find(([key]) => key.includes(k) || k.includes(key));
  return partial ? partial[1] : null;
}
const pdfHref = (slug, page) => `/pdf/${encodeURIComponent(slug)}#page=${page}`;

const showCosts = () => !!state.info?.admin || document.body.classList.contains("debug");
const friendlyModel = (info = state.info) =>
  !info ? "the model"
  : info.model?.includes("nova-micro") ? "Amazon Nova Micro"
  : info.model?.includes("nova") ? "Amazon Nova"
  : info.provider === "bedrock" ? "Amazon Bedrock"
  : info.model || "the model";

function pdfLink(slug, page, label, attrs = {}) {
  if (canOpenPdf(slug)) return h("a", { ...attrs, href: pdfHref(slug, page), target: "_blank", rel: "noopener" }, label);
  // Public readers can't open the PDF, but a citation is never a dead end:
  // the button opens the indexed passage for that page instead.
  return h("button", { ...attrs, type: "button", "data-cite-slug": slug, "data-cite-page": String(page), title: attrs.title || "Read this passage" }, label);
}

// ---------------------------------------------------------------------------
// Accounts: who is signed in, what they may do, and today's remaining quota.
// Local mode (public_mode off) and the administrator are exempt from the gate.
// ---------------------------------------------------------------------------
function renderAccount() {
  const pub = !!state.info?.public_mode, admin = !!state.info?.admin, user = state.user;
  const section = $("#account-section");
  if (section) section.hidden = !pub;
  const signinLink = $("#nav-signin"), box = $("#account-box"), adminNote = $("#account-admin-note");
  if (signinLink) signinLink.hidden = !!user || admin;
  if (box) box.hidden = !user || admin;
  if (adminNote) adminNote.hidden = !(admin && pub);
  const topSignin = $("#topbar-signin");
  if (topSignin) topSignin.hidden = !pub || !!user || admin;
  if (user && box && !admin) {
    $("#account-name").textContent = user.name;
    const meta = user.status === "disabled" ? "Account disabled" : usageLine(user.usage);
    $("#account-meta").replaceChildren(h("span", {}, meta ? `${user.email} · ${meta}` : user.email),
      user.status === "disabled" ? null : usageMeter(user.usage));
  }
  const mySide = $("#my-books-side");
  if (mySide) {
    mySide.hidden = !user || !canAddOwn();
    if (!mySide.hidden) $("#my-books-side-meta").replaceChildren(h("span", {}, storageLine(state.info.my_books)), storageMeter(state.info.my_books));
  }
  // Sign-in screen status box + tab visibility.
  renderSigninStatus();
  // Composer note.
  const note = $("#auth-note");
  if (note) {
    if (!pub || admin) { note.hidden = true; }
    else if (!user) {
      note.hidden = false;
      note.replaceChildren(h("span", {}, "You're browsing without an account — the library and cited passages are open, but asking needs an account."),
        h("a", { href: "#signin" }, "Sign in to ask"));
    } else if (user.status === "disabled") {
      note.hidden = false;
      note.textContent = "This account is disabled. Contact the administrator.";
    } else if (user.usage && user.usage.remaining != null) {
      // Research uses roughly 10x the tokens of a chat answer, so say so when the budget is low.
      note.hidden = false;
      const hint = user.usage.remaining === 0 ? "" : user.usage.remaining < 0.25 * user.usage.limit ? " Research mode uses far more than a chat answer." : "";
      note.replaceChildren(usageMeter(user.usage), h("span", {}, `${usageLine(user.usage)}.${hint}`));
    } else note.hidden = true;
  }
}

function renderSigninStatus() {
  const box = $("#signin-status"), tabs = $("#auth-tabs");
  if (!box) return;
  const user = state.user, admin = state.info?.admin;
  const google = $("#google-signin");
  if (google) google.hidden = !!user || !!admin || !state.info?.google_signin;
  if (admin) {
    box.hidden = false;
    if (tabs) tabs.hidden = true;
    $("#login-form").hidden = true; $("#register-form").hidden = true;
    box.replaceChildren(h("b", {}, "You're signed in as the administrator."),
      h("p", { class: "muted", style: "margin:0" }, "Administrators are exempt from the daily token limit."),
      h("div", { class: "form-actions" }, h("a", { class: "btn btn-primary btn-sm", href: "#/" }, "Go ask"), h("a", { class: "btn btn-sm", href: "#settings" }, "Settings")));
    return;
  }
  if (!user) {
    box.hidden = true;
    if (tabs) tabs.hidden = !(state.info?.allow_signup !== false);
    return;
  }
  box.hidden = false;
  if (tabs) tabs.hidden = true;
  $("#login-form").hidden = true; $("#register-form").hidden = true;
  const line = user.status === "disabled" ? "This account is disabled. Contact the administrator." : usageLine(user.usage);
  box.replaceChildren(h("b", {}, `${user.name} (${user.email})`),
    h("p", { class: "muted", style: "margin:0" }, line),
    h("div", { class: "form-actions" },
      h("a", { class: "btn btn-primary btn-sm", href: "#/" }, "Go ask"),
      h("button", { class: "btn btn-sm", type: "button", onclick: () => doSignOut() }, "Sign out")));
}

async function refreshAuth() {
  try {
    const res = await fetch("/api/auth/me");
    if (res.ok) { state.user = (await res.json()).user; renderAccount(); }
  } catch { /* offline etc: keep last known state */ }
  return state.user;
}

async function doSignOut() {
  try { await fetch("/api/auth/logout", { method: "POST" }); } catch { /* cookie cleared below anyway */ }
  store.set("rag.conversation", null);
  store.set("rag.pending_question", null);
  location.hash = "#/";
  window.location.reload();
}

/** Open the excerpt drawer for one cited page (public: the passage; admin: also the PDF). */
async function openExcerpt(slug, page) {
  const dlg = $("#excerpt-dialog");
  if (!dlg) return;
  const book = state.bookBySlug[slug];
  $("#excerpt-title").textContent = book?.title || "Passage";
  $("#excerpt-meta").textContent = `p. ${page} · the exact passage behind this citation`;
  const body = $("#excerpt-body"), foot = $("#excerpt-foot");
  body.replaceChildren(h("p", { class: "muted" }, "Loading…"));
  foot.replaceChildren();
  if (!dlg.open) dlg.showModal();
  try {
    const res = await fetch(`/api/books/${encodeURIComponent(slug)}/pages/${encodeURIComponent(page)}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    if (canOpenPdf(slug)) {
      foot.append(h("a", { class: "btn btn-primary btn-sm", href: pdfHref(slug, page), target: "_blank", rel: "noopener" },
        h("svg", { class: "ic" }, h("use", { href: "#i-book" })), `Open PDF p. ${page}`));
    }
    body.replaceChildren(...(data.passages?.length ? data.passages.map((p) =>
      h("div", { class: "passage" },
        h("div", { class: "p-head" }, [...(p.section_path || []), `pp. ${p.page_start}${p.page_end !== p.page_start ? "–" + p.page_end : ""}`].join(" › ")),
        h("p", {}, p.text))) : [h("p", { class: "muted" }, "No indexed passage starts on this page.")]));
  } catch (e) {
    body.replaceChildren(h("div", { class: "error-box" }, `Couldn't load this passage (${e.message}).`));
  }
}
document.addEventListener("click", (e) => {
  const el = e.target.closest?.("[data-cite-slug]");
  if (el) { e.preventDefault(); openExcerpt(el.dataset.citeSlug, el.dataset.citePage); }
});
$("#excerpt-close")?.addEventListener("click", () => $("#excerpt-dialog").close());
$("#excerpt-dialog")?.addEventListener("click", (e) => { if (e.target.id === "excerpt-dialog") e.target.close(); });

// ---------------------------------------------------------------------------
// Markdown with clickable citations
// ---------------------------------------------------------------------------
// "Book, p. 12" · "Book, pp. 12-14" · "Book, pp. 292-293, 302-303"
const CITE_PART = /^(.+?),\s*(pp?)\.\s*(\d+(?:\s*[-–]\s*\d+)?(?:\s*,\s*\d+(?:\s*[-–]\s*\d+)?)*)$/;

function linkCitations(md) {
  return md.replace(/\[([^\[\]\n]{3,300}?)\](?!\()/g, (whole, inner) => {
    const parts = inner.split(/\s*;\s*/);
    const links = [];
    for (const part of parts) {
      const m = part.match(CITE_PART);
      if (!m) return whole;
      const slug = bookSlugForTitle(m[1]);
      if (!slug) return whole;
      const pages = m[3].replace(/\s*[-–]\s*/g, "–").replace(/\s*,\s*/g, ", ");
      const firstPage = parseInt(m[3], 10);
      const title = state.bookBySlug[slug]?.title || m[1];
      const short = title.length > 26 ? title.slice(0, 24).trimEnd() + "…" : title;
      links.push(state.info?.admin
        ? `<a class="cite" href="${pdfHref(slug, firstPage)}" target="_blank" rel="noopener" title="${esc(title)}, p. ${pages}">${esc(short)} · ${pages}</a>`
        : `<button type="button" class="cite" data-cite-slug="${esc(slug)}" data-cite-page="${firstPage}" title="${esc(title)}, p. ${pages}">${esc(short)} · ${pages}</button>`);
    }
    return links.join("");
  });
}

function renderMarkdown(md) {
  const html = marked.parse(linkCitations(md || ""), { gfm: true, breaks: false });
  const clean = DOMPurify.sanitize(html, { ADD_ATTR: ["target"] });
  const tpl = document.createElement("template");
  tpl.innerHTML = clean;
  tpl.content.querySelectorAll('a[href^="http"]').forEach((a) => { a.target = "_blank"; a.rel = "noopener noreferrer"; a.classList.add("ext"); });
  // If the sanitizer stripped the button/data attributes, rebuild them from the
  // chip's title ("Book title, p. 554") so public citations still open excerpts.
  tpl.content.querySelectorAll(".cite:not(a):not([data-cite-slug])").forEach((el) => {
    const m = (el.getAttribute("title") || "").match(/^(.+),\s*pp?\.\s*(\d+)/);
    if (!m) return;
    const slug = bookSlugForTitle(m[1]);
    if (!slug) return;
    const btn = document.createElement("button");
    btn.type = "button"; btn.className = "cite"; btn.textContent = el.textContent;
    btn.title = el.getAttribute("title");
    btn.dataset.citeSlug = slug; btn.dataset.citePage = m[2];
    el.replaceWith(btn);
  });
  return tpl.innerHTML;
}

// ---------------------------------------------------------------------------
// Tool result renderers (the "Results" tab)
// ---------------------------------------------------------------------------
function argsSummary(name, input) {
  const b = input.book ? ` · in ${input.book}` : "";
  switch (name) {
    case "keyword_search":
    case "semantic_search":
    case "hybrid_search":
      return `${/["“]/.test(input.query ?? "") ? input.query : `“${input.query ?? ""}”`}${b}`;
    case "explore_concept":
      return `${input.concept ?? ""}${b}`;
    case "find_connection":
      return `${input.from_concept} → ${input.to_concept}`;
    case "list_dir":
      return `/${input.path || ""}`;
    case "read_file":
      return `${input.path}${input.page ? ` @ page ${input.page}` : input.start_line ? `:${input.start_line}` : ""}`;
    case "grep":
      return `/${input.pattern}/ in /${input.path || ""}`;
    case "web_search":
      return `“${input.query ?? ""}”`;
    case "fetch_url":
      return `${input.url}${input.query ? ` · “${input.query}”` : ""}`;
    default:
      return JSON.stringify(input);
  }
}

function highlighter(terms) {
  const words = (terms || []).filter((t) => t.length > 1).map(reEsc);
  if (!words.length) return null;
  return new RegExp(`\\b(${words.join("|")})[a-z]*`, "gi");
}

function highlightInto(el, text, rx) {
  if (!rx) { el.textContent = text; return el; }
  let last = 0;
  for (const m of text.matchAll(rx)) {
    el.append(text.slice(last, m.index), h("mark", {}, m[0]));
    last = m.index + m[0].length;
  }
  el.append(text.slice(last));
  return el;
}

function hitItem(hit, { scoreLabel, barPct, extra, rx }) {
  const pages = hit.page_start === hit.page_end ? `p. ${hit.page_start}` : `pp. ${hit.page_start}–${hit.page_end}`;
  const snippet = highlightInto(h("p", { class: "snippet clamped" }), hit.text, rx);
  const more = h("button", { class: "linkish", type: "button", onclick: () => {
    const clamped = snippet.classList.toggle("clamped");
    more.textContent = clamped ? "Show full passage" : "Show less";
  } }, "Show full passage");
  return h("li", { class: "hit" },
    h("div", { class: "hit-rank" }, `#${hit.rank}`),
    h("div", {},
      h("div", { class: "hit-head" },
        h("span", { class: "hit-book" }, hit.book_title),
        pdfLink(hit.book, hit.page_start, state.info?.admin ? `${pages} ↗` : pages,
          { class: "hit-pages", title: state.info?.admin ? "Open the PDF at this page" : `${hit.book_title}, ${pages}` })),
      h("div", { class: "hit-path" }, hit.section_path.join(" › ")),
      h("div", { class: "score" }, h("span", { class: "bar" }, h("i", { style: `width:${Math.max(3, Math.min(100, barPct))}%` })), scoreLabel, extra),
      snippet, more));
}

const R = {};

R.keyword_search = (d) => {
  const st = d.stats;
  const rx = highlighter(st.query_terms);
  const max = Math.max(...d.hits.map((x) => x.score), 1e-9);
  return h("div", {},
    h("div", { class: "kv" },
      h("span", {}, "terms (IDF) ", h("span", { class: "chips" }, st.query_terms.map((t) => h("span", { class: "chip fam" }, `${t} ${st.idf[t] ?? "—"}`)))),
      st.phrases.length ? h("span", {}, "phrases ", h("b", {}, st.phrases.map((p) => `“${p}”`).join(", "))) : null,
      h("span", {}, "matching chunks ", h("b", {}, fmtNum(st.matching_chunks))),
      st.unknown_terms.length ? h("span", {}, "not in vocabulary ", h("b", {}, st.unknown_terms.join(", "))) : null),
    h("ul", { class: "hits" }, d.hits.map((x) => hitItem(x, {
      rx, barPct: (x.score / max) * 100, scoreLabel: `BM25 ${x.score.toFixed(2)}`,
      extra: h("span", { class: "chips" }, Object.entries(x.term_scores || {}).map(([t, v]) => h("span", { class: "chip", title: "this term's BM25 contribution" }, `${t} +${v}`))),
    })))
  );
};

R.semantic_search = (d) => {
  const st = d.stats;
  const dist = st.similarity_distribution;
  const lo = dist.median, hi = Math.max(dist.max, lo + 1e-6);
  return h("div", {},
    h("div", { class: "kv" },
      h("span", {}, "model ", h("b", {}, st.model)),
      h("span", {}, "dims ", h("b", {}, st.dimensions)),
      h("span", {}, "vectors scanned ", h("b", {}, fmtNum(st.vectors_scanned))),
      h("span", {}, "query tokens ", h("b", {}, st.query_tokens)),
      h("span", {}, "cosine max/p99/median ", h("b", {}, `${dist.max} / ${dist.p99} / ${dist.median}`)),
      h("span", { title: "first 8 of the query embedding's dimensions" }, "q[0:8] ", h("b", { class: "mono" }, `[${st.query_vector_head.join(", ")}]`))),
    h("ul", { class: "hits" }, d.hits.map((x) => hitItem(x, {
      barPct: ((x.score - lo) / (hi - lo)) * 100, scoreLabel: `cosine ${x.score.toFixed(4)}`,
    })))
  );
};

R.hybrid_search = (d) => {
  const st = d.stats;
  const rx = highlighter(st.bm25?.query_terms);
  const max = Math.max(...d.hits.map((x) => x.score), 1e-9);
  return h("div", {},
    h("div", { class: "kv" },
      h("span", {}, "fusion ", h("b", {}, `RRF, k=${st.rrf_k}`)),
      h("span", {}, "candidates per ranker ", h("b", {}, st.candidate_pool)),
      h("span", {}, "BM25 matches ", h("b", {}, fmtNum(st.bm25?.matching_chunks))),
      st.vector ? h("span", {}, "vector model ", h("b", {}, st.vector.model)) : h("span", {}, h("b", {}, "vector index unavailable"))),
    h("ul", { class: "hits" }, d.hits.map((x) => hitItem(x, {
      rx, barPct: (x.score / max) * 100, scoreLabel: `RRF ${x.score.toFixed(4)}`,
      extra: h("span", { class: "chips" },
        h("span", { class: "chip", title: x.bm25_score != null ? `BM25 ${x.bm25_score}` : "not in BM25 top" }, `bm25 ${x.ranks.bm25 ? "#" + x.ranks.bm25 : "–"}`),
        h("span", { class: "chip", title: x.cosine != null ? `cosine ${x.cosine}` : "not in vector top" }, `vector ${x.ranks.vector ? "#" + x.ranks.vector : "–"}`)),
    })))
  );
};

function graphSvg(d) {
  // One elliptical ring; labels sit outside their node, anchored away from the centre.
  const W = 460, H = 330, cx = W / 2, cy = H / 2, rx = 108, ry = 118;
  const nb = [
    ...d.neighbors.subtopic.slice(0, 5).map((n) => ({ ...n, kind: "subtopic" })),
    ...d.neighbors.see_also.slice(0, 3).map((n) => ({ ...n, kind: "see_also" })),
    ...d.neighbors.related.slice(0, 8).map((n) => ({ ...n, kind: "related" })),
  ];
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "graph-svg", role: "img", "aria-label": `Concept graph around ${d.concept.name}` });
  const color = { subtopic: "var(--f-structure)", see_also: "var(--f-vector)", related: "var(--f-graph)" };
  const maxW = Math.max(...nb.filter((n) => n.kind === "related").map((n) => n.weight), 0.01);
  nb.forEach((n, i) => {
    const a = (i / nb.length) * Math.PI * 2 - Math.PI / 2;
    n.cos = Math.cos(a); n.sin = Math.sin(a);
    n.x = cx + n.cos * rx; n.y = cy + n.sin * ry;
    const op = n.kind === "related" ? 0.25 + 0.75 * (n.weight / maxW) : 0.8;
    svg.append(s("line", { x1: cx, y1: cy, x2: n.x, y2: n.y, stroke: color[n.kind], "stroke-width": 1.5, "stroke-opacity": op, "stroke-dasharray": n.kind === "see_also" ? "4 3" : null }));
  });
  for (const n of nb) {
    const label = n.name.length > 20 ? n.name.slice(0, 19) + "…" : n.name;
    const anchor = n.cos > 0.12 ? "start" : n.cos < -0.12 ? "end" : "middle";
    const lx = n.x + n.cos * 9;
    const ly = n.y + (anchor === "middle" ? (n.sin > 0 ? 16 : -9) : 3.5);
    const g = s("g", { style: "cursor:pointer" },
      s("title", {}, `${n.name} (${n.kind.replace("_", " ")}${n.kind === "related" ? `, ${n.shared_sections} shared sections, weight ${n.weight}` : ""}). Click to ask about it.`),
      s("circle", { cx: n.x, cy: n.y, r: 3.5 + Math.min(n.books, 10) * 0.45, fill: color[n.kind] }),
      s("text", { x: lx, y: ly, "text-anchor": anchor, "font-size": 10 }, label));
    g.addEventListener("click", () => { input.value = `What do the books say about ${n.name}?`; input.focus(); autosize(); });
    svg.append(g);
  }
  svg.append(s("circle", { cx, cy, r: 12, fill: "var(--accent)" }));
  const title = d.concept.name.length > 28 ? d.concept.name.slice(0, 27) + "…" : d.concept.name;
  svg.append(s("text", { x: cx, y: cy + 4, "text-anchor": "middle", "font-size": 12.5, "font-weight": 700, "paint-order": "stroke", stroke: "var(--surface-2)", "stroke-width": 4, dy: 20 }, title));
  return svg;
}

R.explore_concept = (d) => {
  if (!d.found) return h("div", { class: "error-box" }, `No concept matches “${d.query}”.`);
  const max = Math.max(...d.coverage.map((c) => c.n_pages), 1);
  return h("div", {},
    h("div", { class: "kv" },
      h("span", {}, "concept ", h("b", {}, d.concept.name)),
      d.concept.aliases.length ? h("span", {}, "aliases ", h("b", {}, d.concept.aliases.slice(0, 5).join(", "))) : null,
      h("span", {}, "books ", h("b", {}, d.n_books)),
      h("span", {}, "sections ", h("b", {}, d.n_sections)),
      d.other_matches.length ? h("span", {}, "also matched ", h("b", {}, d.other_matches.map((m) => m.name).join(", "))) : null),
    h("div", { class: "graph-wrap" },
      graphSvg(d),
      h("div", {},
        h("div", { class: "side-label" }, "Coverage by book (indexed pages)"),
        h("ul", { class: "coverage" }, d.coverage.slice(0, 12).map((c) => h("li", {},
          h("div", { class: "row" },
            pdfLink(c.book, c.pages[0] || 1, c.title),
            h("span", { class: "bar" }, h("i", { style: `width:${(c.n_pages / max) * 100}%` })),
            h("span", { class: "n" }, `${c.n_pages} pp`),
            c.sections.length ? h("span", { class: "sub" }, c.sections.slice(0, 2).map((x) => `§ ${x.path.split(" > ").slice(-1)[0]} (p. ${x.page})`).join(" · ")) : null))))),
    ),
    h("div", { class: "kv", style: "margin-top:12px" },
      h("span", {}, h("b", { style: "color:var(--f-structure)" }, "—"), " sub-topic"),
      h("span", {}, h("b", { style: "color:var(--f-vector)" }, "- -"), " see also"),
      h("span", {}, h("b", { style: "color:var(--f-graph)" }, "—"), " co-occurs in the same sections (opacity = strength)"))
  );
};

R.find_connection = (d) => {
  if (!d.found) return h("div", { class: "error-box" }, `No path found${d.from ? ` between ${d.from} and ${d.to}` : ""}.`);
  const chain = [h("span", { class: "node-chip" }, d.hops[0]?.from ?? d.from)];
  for (const hop of d.hops) chain.push(h("span", { class: "edge-label" }, `— ${hop.edge.replace("_", " ")} →`), h("span", { class: "node-chip" }, hop.to));
  return h("div", {},
    h("div", { class: "path-chain" }, chain),
    h("ul", { class: "coverage" }, d.hops.map((hop) => h("li", {},
      h("div", {}, h("b", {}, `${hop.from} → ${hop.to}`), h("span", { class: "edge-label" }, `  ${hop.edge}, weight ${hop.weight}`)),
      hop.evidence.map((e) => h("div", { class: "hit-path" }, `${e.book} › ${e.path} (p. ${e.page})`))))));
};

R.list_dir = (d) => h("ul", { class: "tree" }, d.entries.map((e) => h("li", {},
  h("span", {}, e.type === "dir" ? `📁 ${e.name}` : `📄 ${e.name}`),
  h("span", { class: "meta" }, e.type === "dir" ? `${e.files} files` : `${e.title ?? ""}${e.pages ? ` · pp. ${e.pages}` : ""} · ${e.lines} lines`))));

R.read_file = (d) => h("div", {},
  h("div", { class: "kv" }, h("span", {}, "file ", h("b", { class: "mono" }, d.path)), h("span", {}, "lines ", h("b", {}, `${d.start_line}–${d.end_line} of ${d.total_lines}`))),
  h("div", { class: "code" }, d.lines.map((line, i) => h("div", { class: `ln${line.startsWith("#") ? " h" : ""}${line.startsWith("[page ") ? " pg" : ""}` },
    h("span", {}, d.start_line + i), h("span", {}, line)))));

R.grep = (d) => {
  let rx = null;
  try { rx = new RegExp(d.pattern, "gi"); } catch { /* invalid regex shows plain text */ }
  return h("div", {},
    h("div", { class: "kv" }, h("span", {}, "matches ", h("b", {}, fmtNum(d.total_matches))), h("span", {}, "files ", h("b", {}, `${d.files_matched} / ${d.files_searched}`))),
    h("ul", { class: "hits" }, d.matches.map((m) => h("li", { class: "hit" },
      h("div", { class: "hit-rank" }, ""),
      h("div", {},
        h("div", { class: "hit-path mono" }, `${m.file}:${m.line}${m.page ? ` · p. ${m.page}` : ""}`),
        highlightInto(h("p", { class: "snippet" }), m.text, rx))))));
};

const hostOf = (url) => { try { return new URL(url).hostname.replace(/^www\./, ""); } catch { return url; } };

R.web_search = (d) => h("div", {},
  h("div", { class: "kv" },
    h("span", {}, "engine ", h("b", {}, "DuckDuckGo")),
    h("span", {}, "results ", h("b", {}, d.results.length)),
    h("span", {}, "pages read ", h("b", {}, d.results.filter((r) => r.fetched).length)),
    h("span", {}, "passage ranking ", h("b", {}, "BM25"))),
  h("ul", { class: "hits" }, d.results.map((r) => h("li", { class: "hit" },
    h("div", { class: "hit-rank" }, `#${r.rank}`),
    h("div", {},
      h("div", { class: "hit-head" },
        h("a", { class: "hit-book", href: r.url, target: "_blank", rel: "noopener noreferrer" }, r.title),
        h("span", { class: "hit-pages" }, hostOf(r.url))),
      r.snippet ? h("div", { class: "hit-path" }, r.snippet) : null,
      r.error ? h("div", { class: "error-box" }, `Not read: ${r.error}`) : null,
      (r.passages || []).map((p) => h("div", {},
        h("div", { class: "score" }, h("span", { class: "chip fam" }, `BM25 ${p.score}`)),
        h("p", { class: "snippet" }, p.text))))))));

R.fetch_url = (d) => h("div", {},
  h("div", { class: "kv" },
    h("span", {}, "page ", h("a", { href: d.url, target: "_blank", rel: "noopener noreferrer" }, d.title || hostOf(d.url))),
    h("span", {}, "paragraphs ", h("b", {}, d.paragraphs)),
    d.query ? h("span", {}, "ranked for ", h("b", {}, `“${d.query}”`)) : h("span", {}, h("b", {}, "first passages"))),
  h("ul", { class: "hits" }, d.passages.map((p, i) => h("li", { class: "hit" },
    h("div", { class: "hit-rank" }, `#${i + 1}`),
    h("div", {}, d.query ? h("div", { class: "score" }, h("span", { class: "chip fam" }, `BM25 ${p.score}`)) : null, h("p", { class: "snippet" }, p.text))))));

// ---------------------------------------------------------------------------
// A Turn: one question, its trace of steps, and the answer
// ---------------------------------------------------------------------------
/** Distill a question into O'Reilly keyword search terms (descriptive keywords, not a question). */
function oreillySubject(text) {
  const stop = new Set("what is the a an of how do does did i we you should when why can could explain tell me about please give examples working work specific specifically keep keeping across without within this that it its".split(" "));
  const words = (text || "").toLowerCase().replace(/[^\p{L}\p{N}\s-]/gu, " ").split(/[\s-]+/)
    .filter((w) => w.length > 2 && !stop.has(w));
  return [...new Set(words)].slice(0, 8).join(" ");
}

class Turn {
  /** One run's steps and answer. `embedded` draws it inside `mount` (a research subagent's
   * panel) without the question header; `report` renders its final JSON report. */
  constructor(question, { live = true, convId = null, runIndex = null, mount = thread, embedded = false, report = false, oreilly = false } = {}) {
    this.live = live;
    this.embedded = embedded;
    this.report = report;
    this.question = question;
    this.oreilly = oreilly;
    this.convId = convId;
    this.runIndex = runIndex;
    this.llm = {};
    this.tools = {};
    this.families = [];
    this.text = {};       // iteration -> streamed text
    this.lastIteration = 0;
    this.started = performance.now();
    this.cost = 0;
    this.timeline = { llm: {}, tools: {}, inputStart: {} };

    this.summaryLabel = h("span", { class: "label" }, live ? "Working…" : "How this answer was found");
    this.familyBar = h("span", { class: "family-bar", "aria-hidden": "true" });
    this.summaryMeta = h("span", { class: "meta" });
    this.steps = h("ol", { class: "steps" });
    this.timelineEl = h("div", { class: "dbg timeline" });
    // A chat answer being worked out shows its steps open, above where the answer
    // will stream, so the agent can be watched live: each LLM call and search
    // appears as it happens. Saved answers start collapsed. Research subagents
    // (embedded) keep their own panels and layout.
    this.trace = h("details", { class: "trace", open: live && !embedded },
      h("summary", {}, h("span", { class: "chev" }, "▸"), this.summaryLabel, this.familyBar, this.summaryMeta),
      h("div", { class: "trace-body" }, this.steps, this.timelineEl));
    this.answerBody = h("div", { class: "md" });
    this.answerFoot = h("div", { class: "answer-foot", hidden: true });
    this.answer = h("section", { class: "answer", "aria-live": "polite" }, this.answerBody, this.answerFoot);
    this.answer.hidden = true;
    this.el = embedded
      ? h("article", { class: "turn embedded" }, this.answer, this.trace)
      : h("article", { class: "turn" }, h("div", { class: "question" }, question), this.trace, this.answer);
    mount.append(this.el);
    this.renderPending = false;
  }

  updateSummary(extra = {}) {
    const n = Object.keys(this.llm).length, t = Object.keys(this.tools).length;
    const parts = [`${n} LLM call${n === 1 ? "" : "s"}`, `${t} tool call${t === 1 ? "" : "s"}`];
    if (extra.duration_ms != null) parts.push(fmtMs(extra.duration_ms));
    if (this.cost && showCosts()) parts.push(fmtUsd(this.cost));
    this.summaryMeta.textContent = parts.join(" · ");
  }

  addStep(cls, content) {
    const li = h("li", { class: `step ${cls}` }, h("span", { class: "step-dot" }), content);
    this.steps.append(li);
    return li;
  }

  handle(ev) {
    switch (ev.type) {
      case "llm_start": {
        const head = h("div", { class: "llm-head" }, h("b", {}, `${friendlyModel()} · call ${ev.iteration}`), h("span", {}, `${ev.n_messages} messages in context`), h("span", { class: "meta" }));
        const thinking = h("div", { class: "thinking" });
        const narration = h("div", { class: "narration" });
        const dbg = h("div", { class: "dbg llm-debug" });
        const li = this.addStep("fam-llm running", h("div", {}, head, thinking, narration, dbg));
        this.llm[ev.iteration] = { li, head, thinking, narration, dbg };
        this.timeline.llm[ev.iteration] = { start: ev.t };
        this.lastIteration = ev.iteration;
        this.text[ev.iteration] = "";
        break;
      }
      case "llm_request": {
        const s = this.llm[ev.iteration];
        if (s) s.dbg.prepend(this.requestView(ev));
        break;
      }
      case "thinking_delta": {
        const s = this.llm[ev.iteration];
        if (s) s.thinking.textContent += ev.text;
        break;
      }
      case "text_delta": {
        this.text[ev.iteration] = (this.text[ev.iteration] || "") + ev.text;
        this.showAnswer(this.text[ev.iteration], true);
        break;
      }
      case "fallback": {
        this.addStep("fam-llm", h("div", { class: "llm-head" }, h("b", {}, "Fallback"), `${ev.from_model} declined; ${ev.to_model} continued`));
        break;
      }
      case "llm_end": {
        const s = this.llm[ev.iteration];
        if (!s) break;
        s.li.classList.remove("running");
        const u = ev.usage;
        this.cost += ev.cost_usd || 0;
        $(".meta", s.head).replaceChildren(
          h("span", { title: "uncached input tokens" }, `in ${fmtNum(u.input_tokens)}`),
          h("span", { title: "input tokens served from the prompt cache" }, `cached ${fmtNum(u.cache_read_input_tokens)}`),
          h("span", {}, `out ${fmtNum(u.output_tokens)}`),
          h("span", {}, fmtMs(ev.duration_ms)),
          h("span", {}, `stop: ${ev.stop_reason}`));
        if (!s.thinking.textContent.trim()) s.thinking.remove();
        Object.assign(this.timeline.llm[ev.iteration] || {}, { end: ev.t, ttft: ev.debug?.ttft_ms });
        if (ev.debug) s.dbg.append(this.responseView(ev));
        // Text in a turn that went on to call tools is narration, not the answer.
        if (ev.stop_reason === "tool_use" && this.text[ev.iteration]) {
          s.narration.textContent = this.text[ev.iteration];
          this.text[ev.iteration] = "";
          this.showAnswer("", false);
        }
        this.updateSummary();
        break;
      }
      case "tool_input_start": {
        // The model has started writing a tool call; the card appears on tool_call.
        this.timeline.inputStart[ev.id] = ev.t;
        break;
      }
      case "tool_call": {
        this.timeline.tools[ev.id] = { name: ev.name, family: ev.family, start: ev.t };
        this.addTool(ev);
        this.updateSummary();
        break;
      }
      case "tool_result": {
        if (this.timeline.tools[ev.id]) this.timeline.tools[ev.id].end = ev.t;
        this.finishTool(ev);
        break;
      }
      case "run_end": {
        this.finish(ev);
        break;
      }
      case "error": {
        this.addStep("fam-unknown", h("div", { class: "error-box" }, ev.message));
        break;
      }
    }
    if (this.live) maybeScroll();
  }

  addTool(ev) {
    const fam = ev.family in FAMILIES ? ev.family : "unknown";
    this.families.push(fam);
    this.familyBar.append(h("i", { style: `background:var(--f-${fam === "unknown" ? "llm" : fam})`, title: ev.name }));
    const status = h("span", { class: "tool-status" }, "running…");
    const body = h("div", { class: "tool-body" }, h("div", { class: "hit-path" }, "Waiting for results…"));
    const details = h("details", { class: "tool" },
      h("summary", {},
        h("span", { class: "tag" }, FAMILIES[fam]?.label ?? "Tool"),
        h("span", { class: "tool-name" }, ev.name),
        h("span", { class: "tool-args", title: argsSummary(ev.name, ev.input) }, argsSummary(ev.name, ev.input)),
        status),
      body);
    if (expandAll.checked) details.open = true;
    const li = this.addStep(`fam-${fam} running`, details);
    this.tools[ev.id] = { li, details, status, body, input: ev.input, name: ev.name };
  }

  finishTool(ev) {
    const t = this.tools[ev.id];
    if (!t) return;
    t.li.classList.remove("running");
    t.status.textContent = ev.error ? `failed · ${fmtMs(ev.duration_ms)}` : `✓ ${fmtMs(ev.duration_ms)}`;
    t.status.className = `tool-status ${ev.error ? "err" : "ok"}`;
    const panes = [];
    if (ev.error) {
      panes.push(["Error", h("div", { class: "error-box" }, ev.error)]);
    } else {
      let visual;
      try {
        visual = R[ev.name] ? R[ev.name](ev.data) : null;
      } catch (e) {
        console.error(e);
        visual = h("div", { class: "error-box" }, `Could not render: ${e.message}`);
      }
      if (visual) panes.push(["Results", visual]);
      panes.push(["What the model read", h("pre", { class: "raw" }, ev.text)]);
    }
    panes.push(["Input", h("pre", { class: "raw" }, JSON.stringify(t.input, null, 2))]);
    if (ev.lifecycle) panes.push(["Lifecycle", this.lifecycleView(ev, t), "dbg"]);
    t.body.replaceChildren(tabs(panes));
  }

  requestView(ev) {
    const parts = [h("div", { class: "kv" },
      h("span", {}, "model ", h("b", {}, ev.params?.model)),
      h("span", {}, "effort ", h("b", {}, ev.params?.output_config?.effort)),
      h("span", {}, "max_tokens ", h("b", {}, fmtNum(ev.params?.max_tokens))),
      ev.params?.tool_choice ? h("span", {}, "tool_choice ", h("b", {}, ev.params.tool_choice.type)) : null,
      h("span", {}, "messages ", h("b", {}, `${ev.total_messages} (${ev.new_messages.length} new)`)))];
    parts.push(rawBlock("Parameters", ev.params));
    if (ev.system) parts.push(rawBlock(`System prompt · ${fmtNum(ev.system.length)} chars`, ev.system));
    if (ev.tools) parts.push(rawBlock(`Tool schemas · ${ev.tools.length} tools`, ev.tools));
    const earlier = ev.earlier_messages ? `${ev.earlier_messages} earlier message(s) from previous questions, not repeated. ` : "";
    parts.push(rawBlock(`New messages in this request · ${earlier}${ev.new_messages.length} new`, ev.new_messages));
    return h("details", { class: "dbg-panel" }, h("summary", {}, "Request"), ...parts);
  }

  responseView(ev) {
    const d = ev.debug;
    const kv = h("div", { class: "kv" },
      h("span", {}, "request id ", h("b", { class: "mono" }, d.request_id || "–")),
      h("span", {}, "message id ", h("b", { class: "mono" }, d.message_id || "–")),
      h("span", { title: "time until the first generated token" }, "first token ", h("b", {}, d.ttft_ms != null ? fmtMs(d.ttft_ms) : "–")),
      h("span", {}, "total ", h("b", {}, fmtMs(ev.duration_ms))),
      h("span", {}, "stop ", h("b", {}, ev.stop_reason)),
      h("span", {}, "model ", h("b", {}, ev.model)));
    const parts = [kv];
    if (d.stop_details) parts.push(rawBlock("Stop details", d.stop_details, true));
    parts.push(rawBlock("Usage (raw)", d.usage_raw));
    parts.push(rawBlock(`Content blocks · ${d.content.map((b) => b.type).join(", ")}`, d.content));
    return h("details", { class: "dbg-panel" }, h("summary", {}, "Response"), ...parts);
  }

  lifecycleView(ev, t) {
    const started = this.timeline.inputStart[ev.id];
    const rows = [];
    if (started != null) rows.push(h("li", {}, h("span", { class: "lc-t" }, `${started} ms`), h("b", {}, "model started writing the call")));
    for (const st of ev.lifecycle) {
      const extra = [];
      if (st.changes) for (const [k, [a, b]] of Object.entries(st.changes)) extra.push(h("div", { class: "lc-detail" }, `${k}: ${JSON.stringify(a)} → ${JSON.stringify(b)}`));
      if (st.output_chars != null) extra.push(h("div", { class: "lc-detail" }, `${fmtNum(st.output_chars)} chars (~${fmtNum(st.approx_tokens)} tokens) returned to the model · ${st.sources} sources`));
      if (st.error) extra.push(h("div", { class: "lc-detail err" }, st.error));
      if (st.traceback) extra.push(h("pre", { class: "raw" }, st.traceback));
      rows.push(h("li", {}, h("span", { class: "lc-t" }, `${st.t} ms`), h("b", {}, st.stage.replace("_", " ")), ...extra));
    }
    return h("div", {},
      h("ol", { class: "lifecycle" }, rows),
      h("div", { class: "two-col" },
        rawBlock("Input as the model sent it", ev.raw_input ?? {}, true),
        rawBlock("Input the tool ran with", t.input, true)));
  }

  waterfall(totalMs) {
    const rows = [];
    for (const [it, c] of Object.entries(this.timeline.llm)) if (c.end != null) rows.push({ label: `Model call ${it}`, start: c.start, end: c.end, ttft: c.ttft, cls: "wf-llm" });
    for (const tl of Object.values(this.timeline.tools)) if (tl.end != null) rows.push({ label: tl.name, start: tl.start, end: tl.end, cls: `wf-tool fam-${tl.family in FAMILIES ? tl.family : "unknown"}` });
    if (!rows.length) return h("div");
    rows.sort((a, b) => a.start - b.start);
    const total = Math.max(totalMs || 0, ...rows.map((r) => r.end), 1);
    const pct = (ms) => `${(100 * ms / total).toFixed(2)}%`;
    const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => h("span", { style: `left:${f * 100}%` }, fmtMs(Math.round(f * total))));
    return h("div", {},
      h("div", { class: "side-label" }, "Timeline"),
      h("div", { class: "wf" },
        h("div", { class: "wf-row wf-axis" }, h("span"), h("div", { class: "wf-track" }, ticks)),
        rows.map((r) => {
          const dur = r.end - r.start;
          const bar = h("span", { class: `wf-bar ${r.cls}`, style: `left:${pct(r.start)};width:${pct(Math.max(dur, total / 300))}`,
            title: `${r.label}: ${fmtMs(dur)}${r.ttft != null ? ` (first token after ${fmtMs(r.ttft)})` : ""}` },
            r.ttft != null ? h("i", { class: "wf-wait", style: `width:${Math.min(100, 100 * r.ttft / Math.max(dur, 1)).toFixed(1)}%` }) : null);
          return h("div", { class: "wf-row" }, h("span", { class: "wf-label", title: r.label }, r.label), h("div", { class: "wf-track" }, bar), h("span", { class: "wf-dur" }, fmtMs(dur)));
        })),
      h("div", { class: "wf-legend" }, h("span", {}, h("i", { class: "wf-wait-swatch" }), "waiting for first token"), h("span", {}, h("i", { class: "wf-gen-swatch" }), "generating / running")));
  }

  showAnswer(md, streaming) {
    this.answer.hidden = !md;
    this.pendingMd = md;
    this.pendingStreaming = streaming;
    if (this.renderPending) return;
    this.renderPending = true;
    const draw = () => {
      if (!this.renderPending) return;  // already drawn by the other path
      this.renderPending = false;
      if (this.report) this.answerBody.replaceChildren(renderReport(this.pendingMd, this.pendingStreaming));
      else this.answerBody.innerHTML = renderMarkdown(this.pendingMd);
      this.answerBody.classList.toggle("cursor", !!this.pendingStreaming);
    };
    requestAnimationFrame(draw);
    setTimeout(draw, 80);  // rAF never fires in a hidden tab; don't leave the answer blank meanwhile
  }

  /** Look up O'Reilly titles on this turn's subject and suggest them under the answer. */
  async loadOreillySuggestions() {
    const subject = oreillySubject(this.question);
    if (subject.length < 3) return;
    const panel = h("section", { class: "oreilly-suggestions", "aria-label": "O'Reilly title suggestions" },
      h("div", { class: "side-label" }, `O'Reilly titles on “${subject}” — looking…`));
    this.answer.after(panel);  // right under the answer, wherever the steps sit
    try {
      const res = await fetch("/api/oreilly-suggestions", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ query: subject, n_items: 5 }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (!data.titles?.length) { panel.remove(); return; }
      panel.replaceChildren(
        h("div", { class: "side-label" }, `O'Reilly titles on “${subject}”`),
        h("ul", { class: "oreilly-list" }, data.titles.map((t) => h("li", {},
          h("a", { href: t.url, target: "_blank", rel: "noopener noreferrer" }, t.title),
          h("span", { class: "oreilly-meta" }, [t.authors?.join(", "), t.format, t.year, t.pages ? `${t.pages} pp.` : null].filter(Boolean).join(" · "))))));
    } catch { panel.remove(); }  // suggestions are a nicety; never break the answer over them
  }

  finish(ev) {
    this.summaryLabel.textContent = ev.stop_reason === "error" ? "Stopped with an error" : "How this answer was found";
    this.timelineEl.replaceChildren(this.waterfall(ev.duration_ms));
    for (const s of Object.values(this.llm)) s.li.classList.remove("running");
    if (ev.usage) this.cost = ev.usage.cost_usd;
    this.updateSummary({ duration_ms: ev.duration_ms });
    this.showAnswer(ev.answer || "", false);

    const foot = [];
    const sources = (ev.sources || []).filter((x) => x.page_start || x.url);
    if (sources.length) {
      const items = sources.slice(0, 60).map((x) => x.url ? h("li", {},
        h("a", { href: x.url, target: "_blank", rel: "noopener noreferrer" }, x.book_title || hostOf(x.url)), ` — web, ${hostOf(x.url)}`,
        h("span", { class: "edge-label" }, `  via ${(x.via || []).join(", ")}`)) : h("li", {},
        pdfLink(x.book, x.page_start, `${x.book_title}, p. ${x.page_start}`),
        x.section ? ` — ${x.section.split(" > ").slice(-1)[0]}` : "",
        h("span", { class: "edge-label" }, `  via ${(x.via || []).join(", ")}`)));
      foot.push(h("details", { class: "sources" }, h("summary", {}, `${sources.length} passages consulted`), h("ul", {}, items)));
    }
    if (ev.usage && showCosts()) {
      const u = ev.usage;
      foot.push(h("div", { class: "usage" },
        h("span", {}, h("b", {}, ev.model)),
        h("span", {}, "input ", h("b", {}, fmtNum(u.input_tokens))),
        h("span", {}, "cache read ", h("b", {}, fmtNum(u.cache_read_input_tokens))),
        h("span", {}, "cache write ", h("b", {}, fmtNum(u.cache_creation_input_tokens))),
        h("span", {}, "output ", h("b", {}, fmtNum(u.output_tokens))),
        h("span", {}, "cost ", h("b", {}, fmtUsd(u.cost_usd))),
        h("span", {}, "time ", h("b", {}, fmtMs(ev.duration_ms)))));
    }
    const exportable = ev.answer && ev.stop_reason !== "error" && this.convId != null && this.runIndex != null;
    const actions = [];
    if (ev.answer && ev.stop_reason !== "error") {
      const copyBtn = h("button", { class: "btn btn-sm", type: "button", onclick: async () => {
        try { await navigator.clipboard.writeText(ev.answer); }
        catch { const ta = h("textarea"); ta.value = ev.answer; document.body.append(ta); ta.select(); document.execCommand("copy"); ta.remove(); }
        const label = copyBtn.querySelector("span"); const prev = label.textContent;
        label.textContent = "Copied"; setTimeout(() => { label.textContent = prev; }, 1600);
      } }, h("svg", { class: "ic ic-sm" }, h("use", { href: "#i-copy" })), h("span", {}, "Copy answer"));
      actions.push(copyBtn);
    }
    if (exportable) {
      const base = `/api/conversations/${encodeURIComponent(this.convId)}/runs/${this.runIndex}/export`;
      actions.push(h("span", { class: "spacer" }),
        h("span", { class: "muted" }, "Export"),
        h("a", { class: "btn btn-sm", href: `${base}?format=md`, download: "" }, "Markdown"),
        h("a", { class: "btn btn-sm", href: `${base}?format=pdf`, download: "" }, "PDF"));
    }
    if (actions.length) foot.push(h("div", { class: "answer-actions export" }, ...actions));
    this.answerFoot.replaceChildren(...foot);
    this.answerFoot.hidden = !foot.length;
    if (foot.length) this.answer.hidden = false;
    if (this.oreilly && !this.embedded && ev.answer && ev.stop_reason !== "error") this.loadOreillySuggestions();
  }
}

let tabSeq = 0;
function tabs(panes) {
  const id = `tabs${++tabSeq}`;
  const bar = h("div", { class: "tabs", role: "tablist" });
  const wrap = h("div", {}, bar);
  panes.forEach(([label, content, cls], i) => {
    const pane = h("div", { class: "pane", role: "tabpanel", id: `${id}-${i}`, hidden: i !== 0 }, content);
    const btn = h("button", { type: "button", role: "tab", class: cls, "aria-selected": i === 0 ? "true" : "false", "aria-controls": `${id}-${i}`, onclick: () => {
      bar.querySelectorAll("button").forEach((b) => b.setAttribute("aria-selected", "false"));
      wrap.querySelectorAll(".pane").forEach((p) => (p.hidden = true));
      btn.setAttribute("aria-selected", "true");
      pane.hidden = false;
    } }, label);
    bar.append(btn);
    wrap.append(pane);
  });
  return wrap;
}

// ---------------------------------------------------------------------------
// Research mode: a team of subagents choreographed over an event bus
// ---------------------------------------------------------------------------
const AGENTS = {
  user: { label: "you", desc: "asks the question" },
  planner: { label: "Planner", desc: "splits the question, opens follow-up rounds" },
  librarian: { label: "Librarian", desc: "searches and reads passages" },
  cartographer: { label: "Cartographer", desc: "maps concepts and book structure" },
  web_scout: { label: "Web scout", desc: "checks the public web" },
  writer: { label: "Writer", desc: "drafts the answer from findings" },
  critic: { label: "Critic", desc: "scores drafts, verifies citations" },
  bus: { label: "Bus", desc: "the event bus itself" },
};
const LANES = ["user", "planner", "librarian", "cartographer", "web_scout", "writer", "critic", "bus"];
const agentLabel = (a) => AGENTS[a]?.label ?? a;
const REASONS = { accepted: "Accepted by the critic", max_rounds: "Stopped at the round limit", budget: "Stopped at the budget", stalled: "Stopped: the team stalled", error: "Failed" };

/** A subagent's structured JSON report (findings, plan or review), or the raw text while it streams. */
function renderReport(text, streaming) {
  if (streaming || !text) return h("pre", { class: "raw report-raw" }, text || "");
  let r;
  try { r = JSON.parse(text); } catch { return h("pre", { class: "raw report-raw" }, text); }
  const parts = [];
  if (r.summary != null && r.confidence) {  // specialist findings
    parts.push(h("div", { class: "kv" }, h("span", {}, "confidence ", h("b", { class: `conf conf-${r.confidence}` }, r.confidence))));
    const md = h("div", { class: "md" }); md.innerHTML = renderMarkdown(r.summary); parts.push(md);
    if (r.key_points?.length) parts.push(h("div", { class: "side-label" }, "Key points"), h("ul", { class: "report-list" }, r.key_points.map((p) => h("li", {}, p))));
    if (r.open_questions?.length) parts.push(h("div", { class: "side-label" }, "Not established"), h("ul", { class: "report-list muted" }, r.open_questions.map((p) => h("li", {}, p))));
  } else if (r.sub_questions) {  // plan
    parts.push(h("p", {}, r.approach), h("ol", { class: "report-list" }, r.sub_questions.map((q) => h("li", {}, h("span", { class: `agent-tag a-${q.specialist}` }, agentLabel(q.specialist)), " ", q.question))));
  } else if (r.scores) {  // review
    parts.push(scoreBars(r.scores, null), h("p", {}, r.summary || ""));
    if (r.issues?.length) parts.push(h("ul", { class: "report-list" }, r.issues.map((i) => h("li", {}, i))));
  } else parts.push(h("pre", { class: "raw" }, json(r)));
  return h("div", { class: "report" }, parts);
}

function scoreBars(scores, threshold) {
  return h("div", { class: "scores" }, Object.entries(scores).map(([k, v]) => h("div", { class: `score ${threshold != null && v < threshold ? "low" : ""}` },
    h("span", { class: "score-k" }, k),
    h("span", { class: "score-track" }, h("i", { style: `width:${v * 10}%` }), threshold != null ? h("b", { class: "score-pass", style: `left:${threshold * 10}%`, title: `pass mark ${threshold}` }) : null),
    h("span", { class: "score-v" }, `${v}/10`))));
}

function busSummary(e) {
  const d = e.data || {};
  switch (e.type) {
    case "research.requested": return d.question;
    case "plan.proposed": return d.approach;
    case "subquestion.opened": return `${d.id} → ${agentLabel(d.specialist)}: ${d.question}`;
    case "subquestion.claimed": return `${d.id} claimed`;
    case "findings.reported": return `${d.id}: ${d.confidence} confidence · ${d.tool_calls} tool calls · ${d.sources?.length ?? 0} sources`;
    case "subquestion.failed": return `${d.id}: ${d.error}`;
    case "round.opened": return d.ids?.length ? `round ${e.round} waits for ${d.ids.join(", ")}` : `round ${e.round}: redraft from the critique`;
    case "draft.ready": return `draft ${e.round}: ${(d.answer || "").split(/\s+/).length} words from ${d.findings_used?.length ?? 0} findings`;
    case "review.completed": return `${(d.verdict || "").toUpperCase()} · ${Object.entries(d.scores || {}).map(([k, v]) => `${k} ${v}`).join(", ")} · pass ≥ ${d.threshold}`;
    case "budget.exhausted": return `no more rounds: ${d.reason}`;
    case "research.stalled": return d.reason;
    case "research.finished": return `${REASONS[d.reason] || d.reason} after ${d.rounds} round(s)`;
    case "agent.failed": return `${d.error} (while handling ${d.while})`;
    default: return JSON.stringify(d).slice(0, 140);
  }
}

class ResearchTurn {
  constructor(question, { live = true, convId = null, runIndex = null } = {}) {
    this.live = live;
    this.text = {};
    this.lastIteration = 0;
    this.agents = {};        // scope.run -> {turn, det, status, meta, scope, start, end, cost}
    this.events = [];        // bus events, in order
    this.byId = {};          // bus event id -> {event, dot}
    this.subs = {};          // sub-question id -> row elements
    this.cost = 0;
    this.config = null;
    this.started = Date.now();
    this.maxT = 1;

    this.statusEl = h("div", { class: "rs-status" });
    this.planEl = h("div", { class: "rs-plan" }, h("p", { class: "muted" }, "Waiting for the planner…"));
    this.lanesEl = h("div", { class: "rs-lanes" });
    this.logEl = h("ol", { class: "rs-log" });
    this.agentsEl = h("div", { class: "rs-agents" });
    this.reviewsEl = h("div", { class: "rs-reviews" });
    this.finalMount = h("div", { class: "rs-final" });
    this.extraEl = h("div", { class: "rs-extra" });

    // Every section starts open so the whole team is visible working live: the plan's
    // sub-questions flip to running/done, agents appear with live counters, reviews land.
    const section = (title, body, open = true, cls = "") => h("details", { class: `rs-section ${cls}`, open }, h("summary", {}, title), body);
    this.cardEl = h("div", { class: "rs-card" },
      this.statusEl,
      section("Plan", this.planEl),
      section("Choreography", h("div", {}, this.lanesEl, h("details", { class: "rs-log-wrap" }, h("summary", {}, "Event log"), this.logEl))),
      section("Agents", this.agentsEl),
      section("Reviews", this.reviewsEl));
    this.el = h("article", { class: "turn research" },
      h("div", { class: "question" }, h("span", { class: "rs-badge" }, "Research"), " ", question),
      this.cardEl,
      this.finalMount, this.extraEl);
    thread.append(this.el);
    // The final answer reuses Turn's answer rendering: citations, sources, usage and export.
    this.final = new Turn(question, { live, convId, runIndex, mount: this.finalMount, embedded: true });
    this.final.trace.hidden = true;
    this.renderStatus();
    if (live) this.timer = setInterval(() => this.renderStatus(), 1000);
  }

  set convId(v) { this.final.convId = v; }
  get convId() { return this.final.convId; }
  set runIndex(v) { this.final.runIndex = v; }
  get runIndex() { return this.final.runIndex; }

  handle(ev) {
    if (ev.scope) this.agentEvent(ev);
    else switch (ev.type) {
      case "research_start": this.config = ev.config; this.startT = ev.t; this.renderStatus(); break;
      case "bus": this.busEvent(ev.event); break;
      case "run_end": this.finish(ev); break;
      case "error": this.finalMount.before(h("div", { class: "error-box" }, ev.message)); break;
    }
    if (ev.t != null) this.maxT = Math.max(this.maxT, ev.t);
    if (this.live) maybeScroll();
  }

  // -- subagents: each run gets its own embedded Turn (steps, debug panels, waterfall) --
  agentEvent(ev) {
    const sc = ev.scope;
    let a = this.agents[sc.run];
    if (!a) {
      const status = h("span", { class: "tool-status" }, "running…");
      const meta = h("span", { class: "rs-agent-meta" });
      const body = h("div", { class: "rs-agent-body" });
      const det = h("details", { class: `rs-agent a-${sc.agent}`, "data-run": sc.run },
        h("summary", {}, h("span", { class: `agent-tag a-${sc.agent}` }, agentLabel(sc.agent)),
          h("span", { class: "rs-task" }, `${sc.task} · round ${sc.round}`), meta, status),
        body);
      this.agentsEl.append(det);
      const report = ["planner", "librarian", "cartographer", "web_scout", "critic"].includes(sc.agent);
      a = this.agents[sc.run] = { det, status, meta, scope: sc, cost: 0, start: ev.t, end: null,
        turn: new Turn(sc.task, { live: this.live, mount: body, embedded: true, report }) };
      a.turn.trace.open = false;
    }
    if (ev.type === "llm_end") { a.cost += ev.cost_usd || 0; this.cost += ev.cost_usd || 0; }
    a.turn.handle(ev);
    if (ev.type === "tool_call" || ev.type === "llm_end") {
      a.meta.textContent = `${Object.keys(a.turn.llm).length} LLM · ${Object.keys(a.turn.tools).length} tools · ${fmtUsd(a.cost)}`;
    }
    if (ev.type === "run_end") {
      a.end = ev.t;
      a.status.textContent = ev.stop_reason === "error" ? "failed" : `✓ ${fmtMs(ev.duration_ms)}`;
      a.status.className = `tool-status ${ev.stop_reason === "error" ? "err" : "ok"}`;
      a.meta.textContent = `${ev.iterations} LLM · ${ev.tool_calls} tools · ${fmtUsd(ev.usage?.cost_usd ?? a.cost)}`;
    }
    this.scheduleLanes();
    this.renderStatus();
  }

  // -- the bus: plan, sub-question status, reviews, lanes, log --
  busEvent(e) {
    this.events.push(e);
    this.maxT = Math.max(this.maxT, e.t);
    const d = e.data || {};
    const row = h("li", { "data-ev": e.id },
      h("details", {}, h("summary", {},
        h("span", { class: "rs-t" }, fmtMs(e.t)), h("span", { class: `agent-tag a-${e.source}` }, agentLabel(e.source)),
        h("span", { class: "rs-type" }, e.type), h("span", { class: "rs-sum", title: busSummary(e) }, busSummary(e))),
        h("div", { class: "kv" }, h("span", {}, "id ", h("b", { class: "mono" }, e.id)), h("span", {}, "round ", h("b", {}, e.round)),
          e.caused_by ? h("span", {}, "caused by ", h("a", { href: "#", onclick: (x) => { x.preventDefault(); this.focusEvent(e.caused_by); } }, e.caused_by)) : null),
        h("pre", { class: "raw" }, json(d))));
    this.logEl.append(row);
    this.byId[e.id] = { event: e, row };

    switch (e.type) {
      case "plan.proposed":
        this.ensureSubs(d.approach);
        break;
      case "subquestion.opened": {
        this.ensureSubs();
        const status = h("span", { class: "sq-status open" }, "open");
        const tr = h("tr", { title: d.why || "" }, h("td", { class: "mono" }, d.id), h("td", {}, e.round),
          h("td", {}, h("span", { class: `agent-tag a-${d.specialist}` }, agentLabel(d.specialist))), h("td", {}, d.question), h("td", {}, status));
        tr.addEventListener("click", () => this.openAgent(d.specialist, d.id));
        this.subsBody.append(tr);
        this.subs[d.id] = { tr, status };
        break;
      }
      case "subquestion.claimed": this.setSub(d.id, "running", "running…"); break;
      case "findings.reported": this.setSub(d.id, `done conf-${d.confidence}`, `✓ ${d.confidence}`); break;
      case "subquestion.failed": this.setSub(d.id, "failed", "failed"); break;
      case "review.completed": this.addReview(e); break;
      case "budget.exhausted":
        this.reviewsEl.append(h("div", { class: "rs-stop" }, `No further rounds: ${d.reason === "max_rounds" ? "the round limit was reached" : "the budget was used up"}.`));
        break;
    }
    this.scheduleLanes();
    this.renderStatus();
  }

  ensureSubs(approach) {
    if (this.subsBody) return;
    this.subsBody = h("tbody");
    this.planEl.replaceChildren(approach ? h("p", {}, approach) : "", h("table", { class: "rs-subs" },
      h("thead", {}, h("tr", {}, ["", "Round", "Specialist", "Sub-question", "Status"].map((c) => h("th", {}, c)))), this.subsBody));
  }

  setSub(id, cls, text) {
    const s = this.subs[id];
    if (s) { s.status.className = `sq-status ${cls}`; s.status.textContent = text; }
  }

  openAgent(agent, task) {
    const a = Object.values(this.agents).find((x) => x.scope.agent === agent && x.scope.task === task);
    if (!a) return;
    a.det.open = true;
    a.det.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  focusEvent(id) {
    const x = this.byId[id];
    if (!x) return;
    $(".rs-log-wrap", this.el).open = true;
    const det = $("details", x.row);
    det.open = true;
    x.row.classList.add("flash");
    setTimeout(() => x.row.classList.remove("flash"), 1500);
    x.row.scrollIntoView({ behavior: "smooth", block: "center" });
  }

  addReview(e) {
    const d = e.data;
    const card = h("div", { class: `rs-review ${d.verdict}` },
      h("div", { class: "rs-review-head" }, h("b", {}, `Round ${e.round} review`),
        h("span", { class: `verdict ${d.verdict}` }, d.verdict === "accept" ? "Good enough" : "Needs another round"),
        h("span", { class: "muted" }, `pass mark ${d.threshold}/10 on every criterion · ${d.checks ?? 0} citation checks`)),
      scoreBars(d.scores || {}, d.threshold),
      d.summary ? h("p", {}, d.summary) : null,
      d.issues?.length ? h("ul", { class: "report-list" }, d.issues.map((i) => h("li", {}, i))) : null,
      d.gaps?.length ? h("div", {}, h("div", { class: "side-label" }, "Follow-up research requested"),
        h("ul", { class: "report-list" }, d.gaps.map((g) => h("li", {}, h("span", { class: `agent-tag a-${g.specialist}` }, agentLabel(g.specialist)), " ", g.question)))) : null);
    this.reviewsEl.append(card);
  }

  // -- status bar --
  renderStatus() {
    const c = this.config;
    const running = Object.values(this.agents).filter((a) => a.end == null).length;
    const round = Math.max(1, ...this.events.map((e) => e.round));
    const fin = this.events.find((e) => e.type === "research.finished");
    const elapsed = fin ? fin.t : this.live ? Date.now() - this.started : this.maxT;
    const budget = c?.budget_usd;
    const pct = budget ? Math.min(100, 100 * this.cost / budget) : 0;
    this.statusEl.replaceChildren(
      h("span", { class: `rs-state ${fin ? fin.data.reason : "running"}` }, fin ? REASONS[fin.data.reason] || fin.data.reason : running ? `${running} agent${running === 1 ? "" : "s"} working` : "Working…"),
      h("span", {}, `round ${round}${c ? ` of ${c.max_rounds}` : ""}`),
      showCosts() ? h("span", { class: "rs-budget", title: "spend so far against the research budget" },
        h("span", { class: "rs-meter" }, h("i", { style: `width:${pct.toFixed(1)}%` })), `${fmtUsd(this.cost)}${budget ? ` / $${budget.toFixed(2)}` : ""}`) : null,
      h("span", {}, fmtMs(Math.max(0, Math.round(elapsed / 100) * 100))),
      c ? h("span", { class: "muted" }, `pass ≥ ${c.min_score}/10 · ${c.concurrency} at once`) : null);
  }

  // -- choreography swimlanes: agent activity bars + bus events, linked by caused_by --
  scheduleLanes() {
    if (this.lanesPending) return;
    this.lanesPending = true;
    requestAnimationFrame(() => { this.lanesPending = false; this.renderLanes(); });
  }

  renderLanes() {
    const used = new Set(["user", ...this.events.map((e) => e.source), ...Object.values(this.agents).map((a) => a.scope.agent)]);
    const lanes = LANES.filter((l) => used.has(l));
    const W = 1000, L = 104, R = 16, top = 22, laneH = 30, H = top + lanes.length * laneH + 8;
    const end = Math.max(this.maxT, 1);
    const x = (t) => L + (W - L - R) * Math.min(1, t / end);
    const y = (lane) => top + lanes.indexOf(lane) * laneH + laneH / 2;
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "lanes-svg", role: "img", "aria-label": "Swimlanes: one row per agent, bars show when each subagent was working, dots are bus events, lines connect each event to the event that caused it" });
    for (const f of [0, 0.25, 0.5, 0.75, 1]) {
      svg.append(s("line", { x1: x(f * end), x2: x(f * end), y1: top - 6, y2: H - 4, class: "lane-grid" }),
        s("text", { x: x(f * end), y: 12, class: "lane-tick", "text-anchor": f === 0 ? "start" : f === 1 ? "end" : "middle" }, fmtMs(Math.round(f * end))));
    }
    lanes.forEach((l) => {
      svg.append(s("text", { x: 4, y: y(l) + 4, class: `lane-label a-${l}` }, agentLabel(l)),
        s("line", { x1: L, x2: W - R, y1: y(l), y2: y(l), class: "lane-line" }));
    });
    for (const a of Object.values(this.agents)) {
      const x1 = x(a.start ?? 0), x2 = x(a.end ?? end);
      const bar = s("rect", { x: x1, y: y(a.scope.agent) - 7, width: Math.max(3, x2 - x1), height: 14, rx: 3, class: `lane-bar a-${a.scope.agent}${a.end == null ? " running" : ""}` },
        s("title", {}, `${agentLabel(a.scope.agent)} · ${a.scope.task}: ${a.end == null ? "running" : fmtMs(a.end - a.start)}`));
      bar.addEventListener("click", () => { a.det.open = true; a.det.scrollIntoView({ behavior: "smooth", block: "start" }); });
      svg.append(bar);
    }
    const pos = {};
    for (const e of this.events) pos[e.id] = [x(e.t), y(LANES.includes(e.source) ? e.source : "bus")];
    for (const e of this.events) {
      const from = e.caused_by && pos[e.caused_by];
      if (from) {
        const [x1, y1] = from, [x2, y2] = pos[e.id];
        svg.append(s("path", { d: `M${x1},${y1} C${x1 + 18},${y1} ${x2 - 18},${y2} ${x2},${y2}`, class: "lane-link" }));
      }
    }
    for (const e of this.events) {
      const [cx, cy] = pos[e.id];
      const dot = s("circle", { cx, cy, r: e.type === "research.finished" ? 6 : 4.5, class: `lane-dot t-${e.type.replace(/\./g, "-")}` },
        s("title", {}, `${fmtMs(e.t)} · ${e.source} ⇢ ${e.type}\n${busSummary(e)}`));
      dot.addEventListener("click", () => this.focusEvent(e.id));
      svg.append(dot);
    }
    this.lanesEl.replaceChildren(svg, h("div", { class: "lane-legend" },
      h("span", {}, h("i", { class: "lg-bar" }), "subagent working (click to open)"),
      h("span", {}, h("i", { class: "lg-dot" }), "bus event (click for details)"),
      h("span", {}, h("i", { class: "lg-link" }), "caused by")));
  }

  finish(ev) {
    clearInterval(this.timer);
    this.renderStatus();
    this.final.finish(ev);
    if (ev.usage) this.cost = ev.usage.cost_usd ?? this.cost;
    this.renderStatus();
    const parts = [];
    const by = ev.usage?.by_agent;
    if (by && Object.keys(by).length) {
      parts.push(h("details", { class: "rs-section", open: false }, h("summary", {}, "Cost by agent"),
        h("table", { class: "rs-usage" },
          h("thead", {}, h("tr", {}, ["Agent", "LLM calls", "Tool calls", "Input", "Cache read", "Output", "Cost"].map((c) => h("th", {}, c)))),
          h("tbody", {}, Object.entries(by).map(([agent, u]) => h("tr", {},
            h("td", {}, h("span", { class: `agent-tag a-${agent}` }, agentLabel(agent))), h("td", {}, u.llm_calls), h("td", {}, u.tool_calls),
            h("td", {}, fmtNum(u.input_tokens)), h("td", {}, fmtNum(u.cache_read_input_tokens)), h("td", {}, fmtNum(u.output_tokens)), h("td", {}, fmtUsd(u.cost_usd))))))));
    }
    const runs = Object.values(this.agents).filter((a) => a.end != null);
    if (runs.length) parts.push(h("details", { class: "rs-section dbg", open: true }, h("summary", {}, "Timeline across agents"), this.waterfall(runs, ev.duration_ms)));
    this.extraEl.replaceChildren(...parts);
  }

  waterfall(runs, totalMs) {
    const total = Math.max(totalMs || 0, ...runs.map((a) => a.end), 1);
    const pct = (ms) => `${(100 * ms / total).toFixed(2)}%`;
    const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => h("span", { style: `left:${f * 100}%` }, fmtMs(Math.round(f * total))));
    return h("div", { class: "wf" },
      h("div", { class: "wf-row wf-axis" }, h("span"), h("div", { class: "wf-track" }, ticks)),
      runs.sort((p, q) => p.start - q.start).map((a) => h("div", { class: "wf-row" },
        h("span", { class: "wf-label", title: a.scope.run }, `${a.scope.agent}:${a.scope.task}`),
        h("div", { class: "wf-track" }, h("span", { class: `wf-bar a-${a.scope.agent}`, style: `left:${pct(a.start)};width:${pct(Math.max(a.end - a.start, total / 300))}`, title: `${fmtMs(a.end - a.start)} · ${fmtUsd(a.cost)}` })),
        h("span", { class: "wf-dur" }, fmtMs(a.end - a.start)))));
  }
}

// ---------------------------------------------------------------------------
// Adding a book: upload, then watch every ingestion step live
// ---------------------------------------------------------------------------
const STEP_TITLES = {
  upload: "Upload", validate: "Check the PDF", extract: "Extract text and structure", index_terms: "Parse the back-of-book index",
  library: "Write chapter files", chunk: "Split into chunks", graph: "Rebuild the concept graph", embed: "Embed new chunks", reload: "Reload the search indexes",
};
const fmtBytes = (n) => (n > 1e6 ? `${(n / 1048576).toFixed(1)} MB` : `${Math.round(n / 1024)} KB`);
const kv = (pairs) => h("div", { class: "kv" }, pairs.filter(([, v]) => v != null && v !== "").map(([k, v]) => h("span", {}, `${k} `, h("b", {}, v))));

const STEP_DETAIL = {
  validate: (d) => kv([["title", d.title], ["author", d.author], ["pages", d.pages], ["size", d.size && fmtBytes(d.size)],
    ["text", d.tokens != null ? `~${fmtTokens(d.tokens)} tokens` : null], ["outline entries", d.outline_entries], ["back-of-book index", d.has_index ? "yes" : "not found"], ["saved as", d.file]]),
  extract: (d) => {
    const f = d.focus;
    if (!f) return kv([["books", d.books], ["from cache", d.from_cache]]);
    return h("div", {},
      kv([["units", f.units], ["sections", f.sections], ["paragraphs", fmtNum(f.paragraphs)],
        ["page offset", f.page_offset != null ? `PDF = printed + ${f.page_offset}` : "not detected"], ["index starts", f.index_page && `PDF p. ${f.index_page}`],
        ["other books", `${d.from_cache} loaded from cache`]]),
      h("div", { class: "side-label" }, "Outline found"),
      h("ol", { class: "outline" }, f.outline.map((u) => h("li", {}, h("span", {}, u.title), h("span", { class: "meta" }, `pp. ${u.pages[0]}–${u.pages[1]}${u.part ? ` · ${u.part}` : ""}`)))));
  },
  index_terms: (d) => d.entries == null ? null : h("div", {}, kv([["entries", fmtNum(d.entries)], ["with pages", fmtNum(d.with_pages)]]),
    h("div", { class: "chips" }, (d.sample || []).map((t) => h("span", { class: "chip" }, t)))),
  library: (d) => d.files ? h("div", {}, kv([["folder", `library/${d.folder}`], ["files", d.files.length]]),
    h("ul", { class: "tree" }, d.files.slice(0, 14).map((f) => h("li", {}, `📄 ${f.split("/").slice(1).join("/")}`)), d.files.length > 14 ? h("li", {}, `… ${d.files.length - 14} more`) : null)) : null,
  chunk: (d) => h("div", {}, kv([["this book", d.book_chunks != null ? fmtNum(d.book_chunks) : null], ["median words", d.book_median_words ?? d.median_words],
    ["library total", fmtNum(d.total)]]),
    d.sample ? h("div", { class: "chunk-sample" }, h("div", { class: "hit-path" }, `${d.sample.header} · pp. ${d.sample.pages[0]}–${d.sample.pages[1]}`), h("p", { class: "snippet clamped" }, d.sample.text)) : null),
  graph: (d) => h("div", {}, kv([["concepts", `${fmtNum(d.concepts_before)} → ${fmtNum(d.concepts_after)}`], ["edges", `${fmtNum(d.edges_before)} → ${fmtNum(d.edges_after)}`],
    ["this book's concepts", d.book_concepts != null ? fmtNum(d.book_concepts) : null], ["new to the library", d.new_concepts], ["shared with other books", d.shared_concepts]]),
    d.new_sample?.length ? h("div", { class: "chips" }, d.new_sample.map((t) => h("span", { class: "chip fam" }, t))) : null),
  embed: (d) => kv([["embedded", d.embedded != null ? fmtNum(d.embedded) : null], ["already cached", d.cached != null ? fmtNum(d.cached) : null],
    ["tokens", d.tokens != null ? fmtNum(d.tokens) : null], ["requests", d.requests], ["model", d.model]]),
  reload: (d) => kv([["books", d.books], ["chunks", fmtNum(d.chunks)], ["BM25 terms", fmtNum(d.bm25_vocabulary)],
    ["vectors", d.vectors ? `${fmtNum(d.vectors[0])} × ${d.vectors[1]}` : "not built"], ["concepts", fmtNum(d.concepts)]]),
};

class IngestCard {
  constructor(filename, size, { mine = false } = {}) {
    this.mine = mine;  // an account's own (private) book, not the shared library
    this.steps = {};
    this.jobId = null;
    this.lastSeq = 0;
    this.terminal = false;
    this.status = h("span", { class: "pill" }, "uploading");
    this.list = h("ol", { class: "steps" });
    this.foot = h("div", { class: "ingest-foot", hidden: true });
    this.el = h("article", { class: "turn" },
      h("section", { class: "trace ingest" },
        h("div", { class: "ingest-head" }, h("span", { class: "label" }, mine ? "Adding to your books" : "Adding a book"), h("span", { class: "mono" }, filename),
          h("span", { class: "meta" }, fmtBytes(size)), this.status),
        h("div", { class: "trace-body" }, this.list, this.foot)));
    $("#empty")?.remove();
    setView("chat");
    thread.append(this.el);
    stickToBottom = true; maybeScroll();
  }

  step(id) {
    if (!this.steps[id]) {
      const title = h("b", {}, STEP_TITLES[id] || id);
      const msg = h("span", { class: "step-msg" });
      const meta = h("span", { class: "meta" });
      const bar = h("div", { class: "progress", hidden: true }, h("i"), h("span", { class: "progress-label" }));
      const logs = h("div", { class: "step-logs" });
      const detail = h("div", { class: "step-detail" });
      const li = h("li", { class: "step fam-llm running" }, h("span", { class: "step-dot" }),
        h("div", {}, h("div", { class: "llm-head" }, title, msg, meta), bar, logs, detail));
      this.list.append(li);
      this.steps[id] = { li, title, msg, meta, bar, logs, detail };
    }
    return this.steps[id];
  }

  uploadProgress(loaded, total) {
    const s = this.step("upload");
    this.setBar(s, loaded, total, `${fmtBytes(loaded)} of ${fmtBytes(total)}`);
    if (loaded >= total) { s.li.className = "step fam-ok"; s.msg.textContent = "sent to the server"; s.bar.hidden = true; }
  }

  setBar(s, done, total, label) {
    s.bar.hidden = false;
    s.bar.firstChild.style.width = `${Math.min(100, (100 * done) / Math.max(total, 1)).toFixed(1)}%`;
    s.bar.lastChild.textContent = label;
  }

  fail(message) {
    this.terminal = true;
    this.status.textContent = "failed"; this.status.className = "pill err";
    for (const s of Object.values(this.steps)) s.li.classList.remove("running");
    this.foot.hidden = false;
    this.foot.replaceChildren(...[h("div", { class: "error-box" }, message), this.jobId ?
      h("button", { class: "btn btn-sm", type: "button", onclick: () => this.retry() }, "Retry") : null].filter(Boolean));
  }

  async retry() {
    try {
      const res = await fetch(`/api/jobs/${encodeURIComponent(this.jobId)}/retry`, { method: "POST" });
      const body = await res.json();
      if (!res.ok) throw new Error(errText(body, res.status));
      this.terminal = false;
      this.attach(this.jobId);
      if (this.mine) loadMyBooks();
    } catch (e) { this.fail(`Could not retry: ${e.message}`); }
  }

  async attach(jobId) {
    this.jobId = jobId;
    try {
      const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/events?after=${this.lastSeq}`);
      if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let i;
        while ((i = buf.indexOf("\n\n")) >= 0) {
          const chunk = buf.slice(0, i); buf = buf.slice(i + 2);
          for (const line of chunk.split("\n")) if (line.startsWith("data: ")) this.handle(JSON.parse(line.slice(6)));
        }
      }
    } catch {
      if (!this.terminal) this.status.textContent = "reconnecting";
    }
    if (!this.terminal) setTimeout(() => this.attach(jobId), 2000);
  }

  handle(ev) {
    if (ev.seq) this.lastSeq = ev.seq;
    if (ev.type === "retry") {
      this.terminal = false; this.steps = {}; this.list.replaceChildren(); this.foot.hidden = true;
      this.status.textContent = "queued"; this.status.className = "pill";
    } else if (ev.type === "queued" || ev.type === "recovered") {
      this.status.textContent = "queued";
    } else if (ev.type === "started") {
      this.status.textContent = "processing";
    } else if (ev.type === "step") {
      const s = this.step(ev.step);
      if (ev.title) s.title.textContent = ev.title;
      s.li.className = `step ${ev.status === "running" ? "fam-llm running" : ev.status === "error" ? "fam-err" : ev.status === "skipped" ? "fam-skip" : "fam-ok"}`;
      if (ev.status !== "running") {
        s.bar.hidden = true;
        s.meta.textContent = ev.duration_ms != null ? fmtMs(ev.duration_ms) : "";
        s.msg.textContent = ev.status === "error" ? ev.error : (ev.message || "");
        const render = STEP_DETAIL[ev.step];
        const view = ev.detail && render ? render(ev.detail) : null;
        s.detail.replaceChildren(...[view, ev.detail && Object.keys(ev.detail).length ? h("div", { class: "dbg" }, rawBlock("Raw detail", ev.detail)) : null].filter(Boolean));
      }
    } else if (ev.type === "progress") {
      this.setBar(this.step(ev.step), ev.done, ev.total, `${fmtNum(ev.done)} / ${fmtNum(ev.total)} ${ev.label}`);
    } else if (ev.type === "log") {
      this.step(ev.step).logs.append(h("div", {}, ev.message));
    } else if (ev.type === "done") {
      this.terminal = true;
      this.status.textContent = "ready"; this.status.className = "pill ok";
      this.foot.hidden = false;
      const title = ev.book?.title || "this book";
      this.foot.replaceChildren(
        h("div", { class: "ingest-done" }, h("b", {}, title), this.mine
          ? ` is in your books (${ev.duration_s}s). Only your questions search it.`
          : ` is in the library and searchable (${ev.duration_s}s).`),
        h("button", { class: "btn btn-primary btn-sm", type: "button", onclick: () => {
          input.value = `What is "${title}" about, and how is it organized?`; autosize(); input.focus();
        } }, "Ask about this book"));
      refreshInfo();
      if (this.mine) loadMyBooks();
    } else if (ev.type === "error") {
      this.fail(ev.removed_file ? `${ev.message} The file was not added.` : ev.message);
      if (this.mine) loadMyBooks();
    } else if (ev.type === "job" && ev.status === "error" && ev.error && this.status.textContent !== "failed") {
      this.fail(ev.error);
    }
    maybeScroll();
  }
}

async function ensureAdmin() {
  if (state.info?.admin) return true;
  const token = window.prompt("Administrator token required to add a book:");
  if (!token) return false;
  try {
    const res = await fetch("/api/admin/session", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ token }),
    });
    if (!res.ok) return false;
    await refreshInfo();
    return !!state.info?.admin;
  } catch { return false; }
}

/** Why this file can't be added right now, checked before any byte is sent (the server checks again). */
function uploadProblem(file) {
  if (!/\.pdf$/i.test(file.name) && file.type !== "application/pdf") return "Only PDF files can be added.";
  if (state.info?.admin) return null;
  if (state.user?.status === "disabled") return "This account is disabled.";
  const m = state.info?.my_books;
  if (!m) return null;
  if (file.size > m.per_book_limit) return `This PDF is ${fmtSize(file.size)}; each book can be at most ${fmtSize(m.per_book_limit)}.`;
  if (m.books_limit && m.books >= m.books_limit)
    return `You have ${m.books} books, the most an account can have. Remove one of your books to add another.`;
  if (m.used + file.size > m.limit)
    return `Not enough space: this PDF is ${fmtSize(file.size)} and you have ${fmtSize(Math.max(0, m.limit - m.used))} of ${fmtSize(m.limit)} left. Remove one of your books to make room.`;
  if (m.uploads_per_day && m.uploads_today >= m.uploads_per_day) return `You can add ${m.uploads_per_day} books a day. Try again after midnight UTC.`;
  return null;
}

async function uploadBook(file) {
  if (!file) return;
  const mine = canAddOwn();
  const problem = uploadProblem(file);
  if (problem) {
    new IngestCard(file.name, file.size, { mine }).fail(problem);
    return;
  }
  // Not signed in: the administrator can still add to the shared library with the token.
  if (!mine && !await ensureAdmin()) {
    const card = new IngestCard(file.name, file.size);
    card.fail(state.info?.public_mode ? "Sign in to add books of your own." : "Administrator access is required to add a book.");
    return;
  }
  const card = new IngestCard(file.name, file.size, { mine });
  const xhr = new XMLHttpRequest();  // XHR, not fetch: it reports upload progress
  xhr.open("POST", `/api/books?filename=${encodeURIComponent(file.name)}`);
  xhr.setRequestHeader("Content-Type", "application/pdf");
  xhr.upload.onprogress = (e) => e.lengthComputable && card.uploadProgress(e.loaded, e.total);
  xhr.onload = () => {
    let body = {};
    try { body = JSON.parse(xhr.responseText); } catch { /* not JSON */ }
    if (xhr.status >= 200 && xhr.status < 300) {
      card.uploadProgress(file.size, file.size); card.attach(body.id);
      if (mine) loadMyBooks();
    } else card.fail(xhr.status === 413 && !body.detail ? "The file is too large." : errText(body, xhr.status));
  };
  xhr.onerror = () => card.fail("Upload failed: the server could not be reached.");
  xhr.send(file);
}

const bookInput = $("#book-file");
$("#add-book").addEventListener("click", async () => {
  if (await ensureAdmin()) bookInput.click();
});
for (const id of ["#add-my-book", "#my-books-add"]) $(id)?.addEventListener("click", () => bookInput.click());
bookInput.addEventListener("change", () => { uploadBook(bookInput.files[0]); bookInput.value = ""; });
let dragDepth = 0;
window.addEventListener("dragenter", (e) => { if ([...(e.dataTransfer?.types || [])].includes("Files")) { dragDepth++; document.body.classList.add("dropping"); } });
window.addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; document.body.classList.remove("dropping"); } });
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => {
  e.preventDefault(); dragDepth = 0; document.body.classList.remove("dropping");
  uploadBook(e.dataTransfer?.files?.[0]);
});

// ---------------------------------------------------------------------------
// Scrolling, composer, conversations
// ---------------------------------------------------------------------------
let stickToBottom = true;
scroller.addEventListener("scroll", () => {
  stickToBottom = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 120;
});
function maybeScroll() {
  if (stickToBottom) scroller.scrollTop = scroller.scrollHeight;
}

function autosize() {
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight, 200) + "px";
}
input.addEventListener("input", autosize);
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    $("#composer").requestSubmit();
  }
});

function setBusy(b) {
  state.busy = b;
  const sendIcon = sendBtn.querySelector(".ic-send"), stopIcon = sendBtn.querySelector(".ic-stop");
  if (sendIcon) sendIcon.hidden = b;
  if (stopIcon) stopIcon.hidden = !b;
  const label = $("#send-label");
  if (label) label.textContent = b ? "Stop" : "Send";
  sendBtn.setAttribute("aria-label", b ? "Stop generating" : "Send question");
  sendBtn.classList.toggle("btn-primary", !b);
}

$("#composer").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (state.busy) { state.abort?.abort(); return; }
  const question = input.value.trim();
  if (!question) return;
  // Public mode: only signed-in accounts may execute. Browsing stays open.
  if (state.info?.public_mode && !state.info?.admin) {
    const user = state.user;
    if (!user) {
      store.set("rag.pending_question", question);
      switchAuthTab("login");
      location.hash = "#signin";
      return;
    }
    if (user.status === "disabled") {
      const note = $("#auth-note");
      if (note) { note.hidden = false; note.textContent = "This account is disabled. Contact the administrator."; }
      return;
    }
    if (user.usage && user.usage.remaining === 0) { renderAccount(); return; }  // the note already says when it resets
  }
  input.value = "";
  autosize();
  $("#empty")?.remove();
  stickToBottom = true;
  await ask(question);
});

async function ask(question) {
  setView("chat");
  const research = $("#research-mode").checked;
  const oreillyWanted = $("#oreilly-titles").checked
    && !!state.info?.tools?.some((t) => t.family === "mcp" && t.name.endsWith("search_oreilly_content"));
  const turn = research ? new ResearchTurn(question) : new Turn(question, { oreilly: oreillyWanted });
  maybeScroll();
  setBusy(true);
  state.abort = new AbortController();
  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: question, conversation_id: state.conversationId, effort: $("#effort").value, web: $("#web-search").checked, oreilly: $("#oreilly-titles").checked, mode: research ? "research" : "chat" }),
      signal: state.abort.signal,
    });
    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      if (errCodeOf(data) === "sign_in_required") { store.set("rag.pending_question", question); location.hash = "#signin"; }
      throw new Error(errText(data, res.status));
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const chunk = buf.slice(0, i);
        buf = buf.slice(i + 2);
        for (const line of chunk.split("\n")) {
          if (!line.startsWith("data: ")) continue;
          const ev = JSON.parse(line.slice(6));
          if (ev.type === "conversation") {
            state.conversationId = ev.id;
            store.set("rag.conversation", ev.id);
            turn.convId = ev.id;
            turn.runIndex = ev.run_index;
            $("#topbar-title").textContent = question;
          } else {
            turn.handle(ev);
            if (ev.type === "llm_end") chargeLive(ev.usage);
          }
        }
      }
    }
  } catch (err) {
    if (err.name === "AbortError") turn.handle({ type: "error", message: "Stopped." });
    else turn.handle({ type: "error", message: err.message });
    turn.finish({ stop_reason: "error", answer: turn.text[turn.lastIteration] || "" });
  } finally {
    setBusy(false);
    loadConversations();
    refreshAuth();
  }
}

// Move the budget meter as the answer is generated; the server's count (refreshed when the run ends) wins.
function chargeLive(usage) {
  const u = state.user?.usage;
  if (!u || !usage) return;
  const used = ["input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"].reduce((n, k) => n + (usage[k] || 0), 0);
  u.used += used;
  if (u.remaining != null) u.remaining = Math.max(0, u.limit - u.used);
  renderAccount();
}

async function loadConversations() {
  const res = await fetch("/api/conversations");
  const list = res.ok ? await res.json() : [];
  $("#conv-list").replaceChildren(...list.map((c) => {
    const del = h("button", { type: "button", class: "conv-del", title: "Delete this conversation", "aria-label": `Delete ${c.title || "conversation"}` }, "×");
    del.addEventListener("click", async (e) => {
      e.stopPropagation();
      if (!del.classList.contains("confirm")) {  // first click arms, second click deletes
        del.classList.add("confirm"); del.textContent = "Delete?";
        setTimeout(() => { del.classList.remove("confirm"); del.textContent = "×"; }, 3000);
        return;
      }
      const res = await fetch(`/api/conversations/${encodeURIComponent(c.id)}`, { method: "DELETE" });
      if (!res.ok) { del.textContent = "Busy"; return; }
      if (c.id === state.conversationId) { store.set("rag.conversation", null); location.reload(); return; }
      loadConversations();
    });
    return h("li", { class: "conv-item" },
      h("button", { type: "button", class: "conv-open", "aria-current": c.id === state.conversationId ? "true" : "false", title: c.title, onclick: () => openConversation(c.id) }, c.title || "Untitled"),
      del);
  }));
  return list;
}

async function openConversation(id) {
  if (state.busy) return;
  const conv = await (await fetch(`/api/conversations/${id}`)).json();
  state.conversationId = id;
  store.set("rag.conversation", id);
  if (mobile.matches) $(".app").classList.add("sidebar-hidden");
  setView("chat");
  thread.replaceChildren();
  $("#topbar-title").textContent = conv.title;
  conv.runs.forEach((run, runIndex) => {
    // (mode isn't stored in SQLite; a research run is recognisable by its first event)
    const Kind = run.mode === "research" || run.events.some((e) => e.type === "research_start") ? ResearchTurn : Turn;
    const turn = new Kind(run.question, { live: false, convId: id, runIndex });
    for (const ev of run.events) turn.handle(ev);
  });
  loadConversations();
  scroller.scrollTop = scroller.scrollHeight;
}

$("#new-chat").addEventListener("click", () => {
  if (state.busy) return;
  state.conversationId = null;
  store.set("rag.conversation", null);
  location.hash = "";
  window.location.reload();
});
$("#toggle-sidebar").addEventListener("click", () => { $(".app").classList.toggle("sidebar-hidden"); syncBackdrop(); });
window.addEventListener("resize", () => { if (typeof syncBackdrop === "function") syncBackdrop(); });

// Colour theme: system → light → dark → system, persisted across visits.
$("#theme-toggle")?.addEventListener("click", () => {
  const current = store.get("rag.theme");
  const next = current == null ? (window.matchMedia("(prefers-color-scheme: dark)").matches ? "light" : "dark")
    : current === "light" ? "dark" : current === "dark" ? null : "light";
  if (next == null) { delete document.documentElement.dataset.theme; store.set("rag.theme", null); }
  else { document.documentElement.dataset.theme = next; store.set("rag.theme", next); }
});
$("#how-btn")?.addEventListener("click", () => $("#how-dialog").showModal());
$("#how-close")?.addEventListener("click", () => $("#how-dialog").close());
$("#how-dialog")?.addEventListener("click", (e) => { if (e.target.id === "how-dialog") e.target.close(); });
const debugToggle = $("#debug-mode");
debugToggle.checked = store.get("rag.debug") === "1";
document.body.classList.toggle("debug", debugToggle.checked);
debugToggle.addEventListener("change", () => {
  document.body.classList.toggle("debug", debugToggle.checked);
  store.set("rag.debug", debugToggle.checked ? "1" : null);
});
expandAll.addEventListener("change", () => document.querySelectorAll("details.tool").forEach((d) => (d.open = expandAll.checked)));

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------
function hashView() {
  return location.hash === "#library" ? "library" : location.hash === "#settings" ? "settings" : location.hash === "#signin" ? "signin" : "chat";
}

/** Switch between the chat (ask) view, the Library page, Settings, and Sign-in. */
function setView(name) {
  const library = name === "library", settingsView = name === "settings", signinView = name === "signin";
  const lib = $("#library-view"), set = $("#settings-view"), scr = $("#scroller"), comp = $("#composer"), signin = $("#signin-view");
  if (lib) lib.hidden = !library;
  if (set) set.hidden = !settingsView;
  if (signin) signin.hidden = !signinView;
  if (scr) scr.hidden = library || settingsView || signinView;
  if (comp) comp.hidden = library || settingsView || signinView;
  $("#nav-ask")?.setAttribute("aria-current", !library && !settingsView && !signinView ? "page" : "false");
  $("#nav-library")?.setAttribute("aria-current", library ? "page" : "false");
  $("#nav-settings")?.setAttribute("aria-current", settingsView ? "page" : "false");
  if (library) $("#topbar-title").textContent = "Library";
  else if (settingsView) $("#topbar-title").textContent = "Settings";
  else if (signinView) { $("#topbar-title").textContent = "Sign in"; renderSigninStatus(); }
  else if (!state.conversationId) $("#topbar-title").textContent = "New conversation";
  if (settingsView) {
    if (state.info?.admin) { loadMcpServers(); loadUsers(); }
    else { const note = $("#settings-admin-note"), content = $("#settings-content"); if (note) note.hidden = false; if (content) content.hidden = true; }
  }
  if (mobile.matches && (library || settingsView || signinView)) { $(".app").classList.add("sidebar-hidden"); syncBackdrop(); }
}
window.addEventListener("hashchange", () => {
  setView(hashView());
  if (mobile.matches) syncBackdrop();
});

function syncBackdrop() {
  const backdrop = $("#sidebar-backdrop");
  if (!backdrop) return;
  backdrop.hidden = !(mobile.matches && !$(".app").classList.contains("sidebar-hidden"));
}
$("#sidebar-backdrop")?.addEventListener("click", () => { $(".app").classList.add("sidebar-hidden"); syncBackdrop(); });

/** Start a question from a book card (landing shelf or Library page). */
function askAbout(question) {
  if (state.busy) return;
  setView("chat");
  $("#empty")?.remove();
  stickToBottom = true;
  input.value = question;
  autosize();
  $("#composer").requestSubmit();
}

function bookCard(book, { detailed = false } = {}) {
  const actions = h("div", { class: "book-actions" },
    h("button", { class: "btn btn-sm", type: "button", onclick: () => askAbout(`Summarize "${book.title}".`) }, "Summarize"),
    h("button", { class: "btn btn-primary btn-sm", type: "button", onclick: () => askAbout(`What is "${book.title}" about, and how is it organized?`) }, "Ask about this book"));
  const children = [
    book.mine ? h("span", { class: "pill ok book-badge", title: "Your book: only your questions search it" }, "Yours") : null,
    h("h3", { class: "book-title" }, book.title),
    h("p", { class: "book-meta" }, `${book.chapters} chapter${book.chapters === 1 ? "" : "s"} · ${fmtNum(book.pages)} pages`),
  ];
  if (detailed) {
    const body = h("div", {}, h("p", { class: "muted" }, "Loading chapters…"));
    const det = h("details", { class: "book-chapters" }, h("summary", {}, "Chapters"), body);
    det.addEventListener("toggle", async () => {
      if (!det.open || det.dataset.loaded) return;
      det.dataset.loaded = "1";
      try {
        const data = await (await fetch(`/api/books/${encodeURIComponent(book.slug)}`)).json();
        body.replaceChildren(h("ul", {}, (data.chapter_list || []).map((c) =>
          h("li", {}, c.title, h("span", { class: "pages" }, `  · pp. ${c.page_start}–${c.page_end}`)))));
      } catch { body.replaceChildren(h("p", { class: "muted" }, "Chapters unavailable.")); }
    });
    children.push(det);
  }
  children.push(actions);
  return h("article", { class: `book-card${book.mine ? " mine" : ""}` }, ...children.filter(Boolean));
}

/** Suggested questions built from the actual catalog, so they never reference absent books. */
function suggestedQuestions(books) {
  if (!books?.length) return [];
  const [a, b, c] = books;
  const qs = [
    [`What is "${a.title}" about, and how is it organized?`, `start with ${a.title}`],
    [`Summarize chapter 1 of "${a.title}"`, "chapter summary"],
  ];
  if (b) qs.push([`Which books cover the same ground as "${b.title}", and where do they differ?`, "compare across the library"]);
  qs.push(["What do the books say about bounded contexts?", "across the library"]);
  if (b) qs.push([`How do "${a.title}" and "${b.title}" differ in their approach?`, "two books, compared"]);
  if (c) qs.push([`What are the key ideas in "${c.title}"?`, `inside ${c.title}`]);
  return qs.slice(0, 6);
}

const mobile = window.matchMedia("(max-width: 760px)");
if (mobile.matches) $(".app").classList.add("sidebar-hidden");

function renderLibrary(info = state.info, filter = "") {
  const grid = $("#library-grid");
  if (!grid || !info) return;
  const q = filter.trim().toLowerCase();
  const books = info.books.filter((b) => !q || b.title.toLowerCase().includes(q));
  grid.replaceChildren(...books.map((b) => bookCard(b, { detailed: true })));
  const none = $("#library-none");
  if (none) none.hidden = books.length > 0;
}

$("#library-filter-input")?.addEventListener("input", (e) => renderLibrary(state.info, e.target.value));

// ---------------------------------------------------------------------------
// Your books: an account's own PDFs (private to it), from its ingestion jobs.
// ---------------------------------------------------------------------------
const MY_STATUS = { queued: ["Waiting", "pill"], running: ["Adding…", "pill"], done: ["Ready", "pill ok"],
  error: ["Failed", "pill err"], removing: ["Removing…", "pill"] };
let myBooksTimer = null;

/** Fetch this account's jobs; keep polling while one is waiting, being added or being removed. */
async function loadMyBooks() {
  clearTimeout(myBooksTimer);
  if (!canAddOwn()) { state.myJobs = null; renderMyBooks(); return; }
  try {
    const res = await fetch("/api/jobs");
    if (!res.ok) return;
    const jobs = await res.json();
    const before = state.myJobs;
    state.myJobs = jobs;
    const changed = before && (before.length !== jobs.length ||
      before.some((b) => jobs.find((j) => j.id === b.id)?.status !== b.status));
    if (changed) await refreshInfo();  // a book arrived or left: catalog and storage changed
    renderMyBooks();
    if (jobs.some((j) => ["queued", "running", "removing"].includes(j.status))) myBooksTimer = setTimeout(loadMyBooks, 2000);
  } catch { myBooksTimer = setTimeout(loadMyBooks, 5000); }
}

function renderMyBooks() {
  const section = $("#my-books");
  if (!section) return;
  const m = state.info?.my_books;
  section.hidden = !canAddOwn();
  if (section.hidden) return;
  $("#my-books-usage").replaceChildren(storageMeter(m), h("span", {}, storageLine(m)));
  $("#my-books-note").textContent = "Private to you: only your questions search them, alongside the shared library. "
    + `PDFs with a text layer: up to ${fmtSize(m.per_book_limit)} each`
    + (m.books_limit ? `, ${m.books_limit} books` : "")
    + `, ${fmtSize(m.limit)}` + (m.tokens_limit ? ` and ${fmtTokens(m.tokens_limit)} tokens of text in all (a typical book is about 150k)` : " in all")
    + (m.uploads_per_day ? `, ${m.uploads_per_day} a day.` : ".");
  const jobs = state.myJobs || [];
  $("#my-books-list").replaceChildren(...(jobs.length ? jobs.map(myBookItem)
    : [h("li", { class: "my-books-empty" }, "No books of your own yet. Add a PDF and your questions will search it too.")]));
}

function myBookItem(job) {
  const [label, pill] = MY_STATUS[job.status] || [job.status, "pill"];
  const title = job.book?.title || job.filename;
  const actions = [];
  if (job.status === "done") actions.push(h("button", { class: "btn btn-sm", type: "button",
    onclick: () => askAbout(`What is "${title}" about, and how is it organized?`) }, "Ask about it"));
  if (job.status === "error") actions.push(h("button", { class: "btn btn-sm", type: "button", onclick: () => retryMyBook(job) }, "Retry"));
  if (["queued", "done", "error"].includes(job.status)) {
    const word = job.status === "queued" ? "Cancel" : "Remove";
    const del = h("button", { class: "btn btn-sm btn-remove", type: "button" }, word);
    del.addEventListener("click", () => {
      if (!del.classList.contains("confirm")) {  // two clicks: removing deletes the PDF
        del.classList.add("confirm"); del.textContent = `${word} — sure?`;
        setTimeout(() => { del.classList.remove("confirm"); del.textContent = word; }, 3000);
        return;
      }
      removeMyBook(job, del);
    });
    actions.push(del);
  }
  const meta = [job.book?.title ? job.filename : null, fmtSize(job.size), job.tokens ? `~${fmtTokens(job.tokens)} tokens` : null,
    job.status === "error" ? job.error : null].filter(Boolean).join(" · ");
  return h("li", { class: "my-book" },
    h("div", { class: "my-book-head" }, h("b", { class: "my-book-title" }, title), h("span", { class: pill }, label)),
    h("div", { class: "my-book-meta" }, meta),
    actions.length ? h("div", { class: "my-book-actions" }, ...actions) : null);
}

function myBooksMessage(text) {
  const note = $("#my-books-note");
  note.textContent = text; note.classList.add("err");
  setTimeout(() => { note.classList.remove("err"); renderMyBooks(); }, 5000);
}

async function removeMyBook(job, button) {
  button.disabled = true;
  try {
    const res = await fetch(`/api/jobs/${encodeURIComponent(job.id)}`, { method: "DELETE" });
    if (!res.ok) throw new Error(errText(await res.json().catch(() => ({})), res.status));
  } catch (e) { myBooksMessage(`Couldn't remove “${job.book?.title || job.filename}”: ${e.message}`); }
  await loadMyBooks();
}

async function retryMyBook(job) {
  try {
    const res = await fetch(`/api/jobs/${encodeURIComponent(job.id)}/retry`, { method: "POST" });
    if (!res.ok) throw new Error(errText(await res.json().catch(() => ({})), res.status));
    new IngestCard(job.filename, job.size, { mine: true }).attach(job.id);  // watch it again, live
  } catch (e) { myBooksMessage(`Couldn't retry “${job.filename}”: ${e.message}`); }
  await loadMyBooks();
}

// ---------------------------------------------------------------------------
// Sign-in screen: login, register (ready to ask at once), sign out
// ---------------------------------------------------------------------------
function switchAuthTab(which) {
  const login = which === "login";
  const lf = $("#login-form"), rf = $("#register-form");
  if (lf) lf.hidden = !login || !!state.user || !!state.info?.admin;
  if (rf) rf.hidden = login || !!state.user || !!state.info?.admin;
  $("#tab-login")?.setAttribute("aria-pressed", String(login));
  $("#tab-register")?.setAttribute("aria-pressed", String(!login));
  $("#signin-title").textContent = login ? "Sign in to ask" : "Create an account";
}
$("#tab-login")?.addEventListener("click", () => switchAuthTab("login"));
$("#tab-register")?.addEventListener("click", () => switchAuthTab("register"));
$("#sign-out")?.addEventListener("click", () => doSignOut());

function showFormError(sel, msg) {
  const el = $(sel);
  if (!el) return;
  el.hidden = !msg;
  el.textContent = msg || "";
}

async function afterAuth(user) {
  state.user = user;
  await refreshInfo();
  const pendingQ = store.get("rag.pending_question");
  if (user?.status === "active" && pendingQ) {
    store.set("rag.pending_question", null);
    location.hash = "#/";
    setView("chat");
    input.value = pendingQ; autosize();
    $("#composer").requestSubmit();
    return;
  }
  location.hash = "#/";
  setView("chat");
  renderAccount();
}

$("#login-form")?.addEventListener("submit", async (e) => {
  e.preventDefault();
  showFormError("#login-error", "");
  const btn = $("#login-submit"); btn.disabled = true;
  try {
    const res = await fetch("/api/auth/login", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email: $("#login-email").value.trim(), password: $("#login-password").value }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) { showFormError("#login-error", errText(data, res.status)); return; }
    $("#login-password").value = "";
    await afterAuth(data.user);
  } catch (err) { showFormError("#login-error", err.message); }
  finally { btn.disabled = false; }
});

$("#register-form")?.addEventListener("submit", async (e) => {
  e.preventDefault();
  showFormError("#register-error", "");
  const btn = $("#register-submit"); btn.disabled = true;
  try {
    const res = await fetch("/api/auth/register", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: $("#register-name").value.trim(), email: $("#register-email").value.trim(), password: $("#register-password").value }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) { showFormError("#register-error", errText(data, res.status)); return; }
    $("#register-password").value = "";
    await afterAuth(data.user);  // ready to ask right away
  } catch (err) { showFormError("#register-error", err.message); }
  finally { btn.disabled = false; }
});

// ---------------------------------------------------------------------------
// Settings: user accounts (disable, reset passwords, delete)
// ---------------------------------------------------------------------------
const usersState = { users: [] };

async function loadUsers() {
  if (!state.info?.admin) return;
  const res = await fetch("/api/admin/users");
  if (!res.ok) return;
  usersState.users = await res.json();
  renderUsers();
}

function userCard(entry) {
  const u = entry.user, usage = entry.usage;
  const act = async (path, opts = {}) => {
    const res = await fetch(path, { method: opts.method || "POST", headers: { "Content-Type": "application/json" }, body: opts.body ? JSON.stringify(opts.body) : undefined });
    if (res.ok) { await loadUsers(); await refreshAuth(); }
    else alert(errText(await res.json().catch(() => ({})), res.status));
  };
  const buttons = [];
  if (u.status === "active") {
    buttons.push(h("button", { class: "btn btn-sm", type: "button", onclick: () => act(`/api/admin/users/${encodeURIComponent(u.id)}/disable`) }, "Disable"));
  }
  if (u.status === "disabled") {
    buttons.push(h("button", { class: "btn btn-sm", type: "button", onclick: () => act(`/api/admin/users/${encodeURIComponent(u.id)}/enable`) }, "Enable"));
  }
  buttons.push(h("button", { class: "btn btn-sm", type: "button", onclick: () => {
    const pw = window.prompt(`New password for ${u.email} (at least 8 characters):`);
    if (pw) act(`/api/admin/users/${encodeURIComponent(u.id)}/reset-password`, { body: { password: pw } });
  } }, "Reset password"));
  const delBtn = h("button", { class: "btn btn-sm", type: "button" }, "Delete");
  delBtn.addEventListener("click", () => {
    if (!delBtn.classList.contains("confirm")) {
      delBtn.classList.add("confirm"); delBtn.textContent = "Really?";
      setTimeout(() => { delBtn.classList.remove("confirm"); delBtn.textContent = "Delete"; }, 3000);
      return;
    }
    act(`/api/admin/users/${encodeURIComponent(u.id)}`, { method: "DELETE" });
  });
  buttons.push(delBtn);
  const pillClass = u.status === "active" ? "pill ok" : "pill err";
  return h("article", { class: "user-card" },
    h("div", { class: "user-head" }, h("h3", {}, u.name), h("span", { class: pillClass }, u.status)),
    h("div", { class: "user-meta" },
      h("span", {}, u.email),
      u.google ? h("span", { class: "pill", title: "Signs in with Google" }, u.password ? "Google + password" : "Google") : null,
      h("span", {}, `signed up ${fmtWhen(u.created_at)}`),
      usage ? h("span", {}, `${fmtTokens(usage.used)}${usage.limit ? ` / ${fmtTokens(usage.limit)}` : ""} tokens today · ${usage.questions} question${usage.questions === 1 ? "" : "s"}`) : null),
    h("div", { class: "user-actions" }, ...buttons));
}

function renderUsers() {
  const list = $("#users-list");
  if (!list) return;
  list.replaceChildren(...usersState.users.map(userCard));
  const empty = $("#users-empty"), count = $("#users-count");
  if (empty) empty.hidden = usersState.users.length > 0;
  if (count) count.textContent = usersState.users.length ? `${usersState.users.length} account${usersState.users.length === 1 ? "" : "s"}` : "";
  const lim = $("#users-limit");
  if (lim && state.info) lim.textContent = state.info.user_daily_tokens ? `${fmtTokens(state.info.user_daily_tokens)} tokens` : "unlimited tokens";
}

$("#user-create-form")?.addEventListener("submit", async (e) => {
  e.preventDefault();
  showFormError("#user-create-error", "");
  const res = await fetch("/api/admin/users", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name: $("#user-create-name").value.trim(), email: $("#user-create-email").value.trim(), password: $("#user-create-password").value }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) { showFormError("#user-create-error", errText(data, res.status)); return; }
  e.target.reset();
  await loadUsers();
});

// ---------------------------------------------------------------------------
// Settings: external MCP servers (add / edit / remove / test)
// ---------------------------------------------------------------------------
const mcpState = { servers: [], editingId: null };
const fmtWhen = (ts) => ts ? new Date(ts * 1000).toLocaleString() : "";

async function loadMcpServers() {
  const res = await fetch("/api/mcp-servers");
  const note = $("#settings-admin-note"), content = $("#settings-content");
  if (res.status === 401) { if (note) note.hidden = false; if (content) content.hidden = true; return; }
  if (note) note.hidden = true;
  if (content) content.hidden = false;
  if (!res.ok) return;
  mcpState.servers = await res.json();
  renderMcpServers();
}

function mcpStatusPill(s) {
  const lt = s.last_test;
  if (!lt) return h("span", { class: "pill" }, "not tested");
  return lt.ok
    ? h("span", { class: "pill ok" }, `✓ ${lt.tool_count ?? 0} tools · ${lt.latency_ms ?? "—"} ms`)
    : h("span", { class: "pill err" }, "test failed");
}

function mcpServerCard(s) {
  const lt = s.last_test;
  const enabledBox = h("input", { type: "checkbox", checked: s.enabled, "aria-label": `Enable ${s.name}` });
  enabledBox.addEventListener("change", async () => {
    const res = await fetch(`/api/mcp-servers/${encodeURIComponent(s.id)}`, {
      method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ enabled: enabledBox.checked }),
    });
    if (res.ok) { s.enabled = enabledBox.checked; card.classList.toggle("disabled", !s.enabled); }
    else enabledBox.checked = !enabledBox.checked;
  });
  const testBtn = h("button", { class: "btn btn-sm", type: "button" },
    h("svg", { class: "ic ic-sm" }, h("use", { href: "#i-pulse" })), h("span", {}, "Test"));
  testBtn.addEventListener("click", async () => {
    testBtn.disabled = true;
    const result = await runMcpTest({ id: s.id });
    testBtn.disabled = false;
    if (result) await loadMcpServers();
  });
  const editBtn = h("button", { class: "btn btn-sm", type: "button" }, "Edit");
  editBtn.addEventListener("click", () => startEditMcp(s));
  const delBtn = h("button", { class: "btn btn-sm", type: "button" }, "Delete");
  delBtn.addEventListener("click", async () => {
    if (!delBtn.classList.contains("confirm")) {
      delBtn.classList.add("confirm"); delBtn.textContent = "Delete?";
      setTimeout(() => { delBtn.classList.remove("confirm"); delBtn.textContent = "Delete"; }, 3000);
      return;
    }
    const res = await fetch(`/api/mcp-servers/${encodeURIComponent(s.id)}`, { method: "DELETE" });
    if (res.ok) { if (mcpState.editingId === s.id) resetMcpForm(); await loadMcpServers(); }
  });
  const toolsDetails = s.tools?.length ? h("details", { class: "mcp-tools-list" },
    h("summary", {}, `Tools (${s.tools.length})`),
    h("ul", {}, s.tools.map((t) => h("li", {}, h("span", { class: "mono" }, t.name), t.description ? ` — ${t.description}` : "")))) : null;
  const card = h("article", { class: `mcp-server${s.enabled ? "" : " disabled"}` },
    h("div", { class: "mcp-head" },
      h("h3", {}, s.name),
      h("span", { class: "pill" }, s.transport === "sse" ? "SSE" : "Streamable HTTP"),
      s.enabled ? null : h("span", { class: "pill" }, "disabled"),
      h("span", { class: "spacer" , style: "flex:1"})),
    h("p", { class: "mcp-url", title: s.url }, s.url),
    h("div", { class: "mcp-meta" },
      mcpStatusPill(s),
      h("span", {}, s.has_token ? "token set" : "no token"),
      lt?.ok && lt.server_name ? h("span", {}, `${lt.server_name}${lt.version ? " v" + lt.version : ""}`) : null,
      lt ? h("span", {}, fmtWhen(lt.at)) : null),
    lt && !lt.ok && lt.error ? h("div", { class: "mcp-error" }, lt.error) : null,
    toolsDetails,
    h("div", { class: "mcp-actions" },
      h("label", { class: "chip-toggle" }, enabledBox, h("span", {}, "Enabled")),
      h("span", { class: "spacer" }),
      testBtn, editBtn, delBtn));
  return card;
}

function renderMcpServers() {
  const list = $("#mcp-list");
  if (!list) return;
  list.replaceChildren(...mcpState.servers.map(mcpServerCard));
  const empty = $("#mcp-empty"), count = $("#mcp-count");
  if (empty) empty.hidden = mcpState.servers.length > 0;
  if (count) count.textContent = mcpState.servers.length ? `${mcpState.servers.length} configured` : "";
}

function renderMcpTestResult(result) {
  const box = $("#mcp-test-result");
  if (!box) return;
  if (!result.ok) {
    box.replaceChildren(h("div", { class: "mcp-test-result" },
      h("div", { class: "mcp-test-head" }, h("span", { class: "pill err" }, "Connection failed"),
        result.latency_ms != null ? h("span", { class: "muted" }, `${result.latency_ms} ms`) : null),
      h("div", { class: "mcp-error" }, result.error || "Unknown error")));
    return;
  }
  const tools = result.tools || [];
  box.replaceChildren(h("div", { class: "mcp-test-result" },
    h("div", { class: "mcp-test-head" },
      h("span", { class: "pill ok" }, `✓ Connected · ${result.latency_ms} ms`),
      h("b", {}, result.server_name || "MCP server"),
      result.version ? h("span", { class: "muted" }, `v${result.version}`) : null,
      result.protocol_version ? h("span", { class: "muted" }, `protocol ${result.protocol_version}`) : null),
    result.instructions ? h("p", { class: "muted", style: "margin:0" }, result.instructions) : null,
    tools.length ? h("ul", { class: "mcp-tools" }, tools.map((t) => h("li", {},
      h("span", { class: "mono tool-name" }, t.name),
      t.description ? h("span", { class: "tool-desc" }, t.description) : null,
      h("details", {}, h("summary", {}, "input schema"), h("pre", { class: "raw" }, json(t.input_schema))))))
      : h("p", { class: "muted" }, "The server responded but offers no tools.")));
}

async function runMcpTest(payload) {
  const box = $("#mcp-test-result");
  if (box) box.replaceChildren(h("div", { class: "mcp-test-result" }, h("span", { class: "muted" }, "Connecting…")));
  const btn = $("#mcp-test-btn");
  if (btn) btn.disabled = true;
  try {
    const res = await fetch("/api/mcp-servers/test", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) { renderMcpTestResult({ ok: false, error: data.detail || `HTTP ${res.status}` }); return null; }
    renderMcpTestResult(data);
    return data;
  } catch (e) {
    renderMcpTestResult({ ok: false, error: e.message });
    return null;
  } finally {
    if (btn) btn.disabled = false;
  }
}

function resetMcpForm() {
  mcpState.editingId = null;
  $("#mcp-form").reset();
  $("#mcp-enabled").checked = true;
  $("#mcp-token").placeholder = "Stored on the server, never shown back";
  $("#mcp-form-title").textContent = "Add a server";
  $("#mcp-submit").textContent = "Add server";
  $("#mcp-cancel-edit").hidden = true;
}

function startEditMcp(s) {
  mcpState.editingId = s.id;
  $("#mcp-name").value = s.name;
  $("#mcp-url").value = s.url;
  $("#mcp-transport").value = s.transport;
  $("#mcp-enabled").checked = s.enabled;
  const token = $("#mcp-token");
  token.value = "";
  token.placeholder = s.has_token ? "Saved token — leave blank to keep it" : "Bearer token (optional)";
  $("#mcp-form-title").textContent = `Edit “${s.name}”`;
  $("#mcp-submit").textContent = "Save changes";
  $("#mcp-cancel-edit").hidden = false;
  $("#mcp-form").scrollIntoView({ behavior: "smooth", block: "start" });
  $("#mcp-name").focus();
}

$("#mcp-cancel-edit")?.addEventListener("click", resetMcpForm);
$("#mcp-test-btn")?.addEventListener("click", async () => {
  const url = $("#mcp-url").value.trim();
  if (!url && !mcpState.editingId) { renderMcpTestResult({ ok: false, error: "Enter a server URL first." }); return; }
  const result = await runMcpTest({
    id: mcpState.editingId || undefined,
    url: url || undefined,
    transport: $("#mcp-transport").value,
    token: mcpState.editingId ? ($("#mcp-token").value || null) : $("#mcp-token").value,
  });
  if (result?.ok && mcpState.editingId) await loadMcpServers();
});
$("#mcp-form")?.addEventListener("submit", async (e) => {
  e.preventDefault();
  const editing = mcpState.editingId;
  const body = {
    name: $("#mcp-name").value.trim(), url: $("#mcp-url").value.trim(),
    transport: $("#mcp-transport").value,
    token: editing ? ($("#mcp-token").value || null) : $("#mcp-token").value,
    enabled: $("#mcp-enabled").checked,
  };
  const res = await fetch(editing ? `/api/mcp-servers/${encodeURIComponent(editing)}` : "/api/mcp-servers", {
    method: editing ? "PUT" : "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) { renderMcpTestResult({ ok: false, error: data.detail || `HTTP ${res.status}` }); return; }
  resetMcpForm();
  $("#mcp-test-result").replaceChildren();
  await loadMcpServers();
});

/** Catalog (for citation links), sidebar stats and tool legend. Re-run after a book is added. */
async function refreshInfo() {
  const info = await (await fetch("/api/info")).json();
  state.info = info;
  state.user = info.user ?? null;
  if (info.public_mode === false) state.user = null;
  renderAccount();
  if (!info.allow_signup) { const t = $("#tab-register"); if (t) t.hidden = true; }
  state.bookBySlug = {};
  state.bookByKey = [];
  for (const b of info.books) {
    state.bookBySlug[b.slug] = b;
    state.bookByKey.push([normKey(b.title), b.slug]);
  }
  const nBooks = info.books.length;
  $("#brand-sub").textContent = nBooks ? `${nBooks} book${nBooks === 1 ? "" : "s"} · ${friendlyModel(info)}` : "no books yet";
  const navCount = $("#nav-count");
  if (navCount) { navCount.textContent = nBooks ? String(nBooks) : ""; navCount.hidden = !nBooks; }
  const oreillyWrap = $("#oreilly-wrap");
  if (oreillyWrap) oreillyWrap.hidden = !info.tools?.some((t) => t.family === "mcp" && t.name.endsWith("search_oreilly_content"));
  const adminEls = info.admin;
  for (const id of ["#admin-section", "#expand-all-wrap", "#debug-wrap", "#nav-settings"]) $(id).hidden = !adminEls;
  // Landing hero + shelf, and the Library page, all from the live catalog.
  // The hero/shelf/examples live inside #empty, which is removed once a
  // conversation opens — guard every lookup so later refreshes stay harmless.
  const setText = (sel, val) => { const el = $(sel); if (el) el.textContent = val; };
  setText("#hero-title", nBooks ? `Ask ${nBooks} book${nBooks === 1 ? "" : "s"}` : "Ask your library");
  setText("#hero-sub", nBooks
    ? `Answers come only from the ${nBooks} books on the shelf, and every claim cites the passage it came from. Click a citation to read the exact excerpt.`
    : "No books have been added yet. Once a book is on the shelf, you can ask it anything and every answer will cite its passages.");
  const shelfHead = $("#shelf-head"); if (shelfHead) shelfHead.hidden = !nBooks;
  const shelf = $("#shelf"); if (shelf) shelf.replaceChildren(...info.books.slice(0, 6).map((b) => bookCard(b)));
  setText("#library-title", nBooks ? `Library — ${nBooks} book${nBooks === 1 ? "" : "s"}` : "Library");
  setText("#library-sub", info.books.some((b) => b.mine)
    ? "Every book below is searchable. Books marked Yours are private: only your questions search them."
    : "Every book below is searchable. Pick one and ask it something — or start from a question of your own.");
  renderLibrary(info);
  if (!canAddOwn()) state.myJobs = null;
  if (canAddOwn() && !state.myJobs) loadMyBooks();
  else renderMyBooks();
  const suggestions = suggestedQuestions(info.books);
  const exWrap = $("#examples-wrap"); if (exWrap) exWrap.hidden = !suggestions.length;
  const exEl = $("#examples");
  if (exEl) exEl.replaceChildren(...suggestions.map(([q, tag]) =>
    h("button", { class: "example", type: "button", onclick: () => askAbout(q) }, q, h("small", {}, tag))));

  const st = info.stats;
  const rows = [
    ["Books", st.books], ["Chunks", fmtNum(st.chunks)], ["BM25 terms", fmtNum(st.bm25_vocabulary)],
    ["Vectors", st.vector_index ? `${fmtNum(st.vector_index.shape[0])} × ${st.vector_index.shape[1]}` : "not built"],
    ["Concepts", fmtNum(st.graph.concepts)], ["Graph edges", fmtNum(st.graph.edges)],
  ];
  $("#stats").replaceChildren(...rows.flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, v)]));

  const byFam = {};
  for (const t of info.tools) (byFam[t.family] ||= []).push(t.name);
  $("#legend").replaceChildren(...Object.entries(FAMILIES).map(([fam, f]) => h("li", { class: `fam-${fam}` },
    h("span", { class: "tag" }, f.label),
    h("span", {}, f.desc, h("br"), h("span", { class: "tools" }, (byFam[fam] || []).join(", "))))));
  return info;
}

const GOOGLE_ERRORS = {
  google_cancelled: "Google sign-in was cancelled.",
  google_state: "That Google sign-in link expired or was opened in another browser. Please try again.",
  google_failed: "Google sign-in didn't complete. Please try again.",
  google_unverified: "Your Google account's email address isn't verified, so it can't be used here.",
  signup_closed: "New sign-ups are closed. Only existing accounts can sign in.",
  conflict: "That email already belongs to an account linked to a different Google account.",
  account_disabled: "This account is disabled. Contact the administrator.",
  too_many: "Too many sign-ups from this address today. Try again tomorrow.",
};

/** The server redirects to `/?auth=google` or `/?auth_error=<code>` after the Google round trip. */
async function finishGoogleRedirect() {
  const params = new URLSearchParams(location.search);
  const ok = params.get("auth") === "google", err = params.get("auth_error");
  if (!ok && !err) return false;
  history.replaceState(null, "", location.pathname);  // don't re-run on reload
  if (ok) { await afterAuth(state.user); return true; }
  location.hash = "#signin";
  setView("signin");
  showFormError("#google-error", GOOGLE_ERRORS[err] || "Google sign-in didn't complete. Please try again.");
  return true;
}

async function boot() {
  const info = await refreshInfo();
  const st = info.stats;
  const webBox = $("#web-search");
  const savedWeb = store.get("rag.web");
  webBox.checked = savedWeb == null ? info.web_search : savedWeb === "1";
  webBox.addEventListener("change", () => store.set("rag.web", webBox.checked ? "1" : "0"));
  const oreillyBox = $("#oreilly-titles");
  oreillyBox.checked = store.get("rag.oreilly") !== "0";  // on by default when an O'Reilly server is configured
  oreillyBox.addEventListener("change", () => store.set("rag.oreilly", oreillyBox.checked ? "1" : "0"));
  const researchBox = $("#research-mode");
  researchBox.checked = store.get("rag.research") !== "0";  // on by default, like Web and O'Reilly titles
  const syncResearch = () => {
    store.set("rag.research", researchBox.checked ? "1" : "0");  // keep "0": a missing key now means on
    input.placeholder = researchBox.checked ? "Research a question: a team of agents plans, searches, drafts and reviews until it's good enough…" : "Ask about anything in the books…";
  };
  researchBox.addEventListener("change", syncResearch);
  syncResearch();
  $("#effort").replaceChildren(...info.efforts.map((e) => h("option", { value: e, selected: e === info.effort }, e)));
  $("#effort-wrap").hidden = info.efforts.length <= 1;  // a one-option select is just clutter
  setView(location.pathname === "/settings" ? "settings" : location.pathname === "/library" ? "library" : hashView());
  await finishGoogleRedirect();

  const problems = [];
  if (info.provider === "anthropic" && !info.anthropic_key) problems.push("The language model is not configured yet.");
  if (!st.vector_index) problems.push(info.admin
    ? (info.voyage_key ? "Vector index not built yet: run `uv run rag ingest`." : "VOYAGE_API_KEY is not set, so vector search is off (keyword, graph and filesystem search still work).")
    : "Meaning-based (vector) search is being prepared; keyword, graph and chapter search already work.");
  if (problems.length) {
    $("#banner").hidden = false;
    $("#banner").replaceChildren(...problems.map((p) => h("div", {}, p)));
  }
  const convs = await loadConversations();
  const last = store.get("rag.conversation");
  // A deep link to Library/Settings wins over restoring the last conversation.
  if (last && location.pathname === "/" && hashView() === "chat" && convs.some((c) => c.id === last)) await openConversation(last);
  // Replay recent jobs, including those recovered after a server restart.
  if (info.admin) {
    const jobsResponse = await fetch("/api/jobs");
    if (jobsResponse.ok) {
      const jobs = await jobsResponse.json();
      for (const job of jobs.slice(0, 20).reverse()) new IngestCard(job.filename, job.size).attach(job.id);
    }
  } else if (canAddOwn()) {
    // An account's finished books are listed under Library › Your books; only replay ones still in progress.
    await loadMyBooks();
    for (const job of (state.myJobs || []).filter((j) => j.status === "queued" || j.status === "running").reverse())
      new IngestCard(job.filename, job.size, { mine: true }).attach(job.id);
  }
  if (info.admin) { loadMcpServers(); loadUsers(); }
  switchAuthTab("login");
  renderAccount();
  input.focus();
}

boot().catch((e) => {
  $("#banner").hidden = false;
  $("#banner").textContent = `Failed to load: ${e.message}`;
});
