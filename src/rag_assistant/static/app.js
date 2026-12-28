"use strict";

/**
 * Bilingual Arabic (RTL) / English (LTR) Demo UI controller.
 *
 * Security: All untrusted server data (answers, filenames, snippets, errors) is rendered
 * exclusively via textContent and DOM element creation APIs to prevent DOM-based XSS.
 * Performance: In-flight request locks disable submit buttons to prevent duplicate calls.
 */

const TRANSLATIONS = {
  en: {
    pageTitle: "Bilingual RAG Document Assistant",
    appTitle: "Bilingual RAG Document Assistant",
    appSubtitle: "Grounded Arabic & English Q&A with verifiable page-level citations",
    statusChecking: "Checking service…",
    statusReady: "API Ready • LLM Configured",
    statusNoLlm: "API Ready • LLM Key Missing",
    statusOffline: "Service status unavailable",
    ingestHeading: "Document Ingestion",
    ingestDescription:
      "Upload an Arabic, English, or bilingual PDF to index it for citation-grounded search.",
    pdfLabel: "Select PDF Document",
    noFileSelected: "No PDF file selected",
    pdfHint: "PDF files only (.pdf)",
    ingestBtn: "Upload & Index PDF",
    ingestBtnLoading: "Indexing PDF…",
    ingestSelectError: "Please choose a PDF file before uploading.",
    ingestTypeError: "Only PDF files (.pdf) are supported.",
    ingestSuccessTitle: "Document indexed successfully",
    ingestDuplicateTitle: "Duplicate document skipped (already indexed)",
    ingestFileLabel: "File",
    ingestPagesLabel: "Pages",
    ingestChunksLabel: "Chunks indexed",
    ingestHashLabel: "SHA-256",
    ingestWarningsLabel: "Warnings",
    queryHeading: "Grounded Q&A & Citations",
    queryDescription:
      "Ask a question in Arabic or English. Answers are grounded strictly in indexed document chunks.",
    queryLabel: "Your Question",
    queryPlaceholder: "Ask about your indexed PDFs in English or العربية…",
    topKLabel: "Top-K Chunks",
    queryBtn: "Ask Assistant",
    queryBtnLoading: "Searching & Generating…",
    queryEmptyError: "Please enter a question in Arabic or English.",
    answerHeading: "Answer",
    citationsHeading: "Source Citations",
    badgeGrounded: "Grounded",
    badgeAbstained: "Insufficient Information (Abstained)",
    badgeCached: "Cached",
    langPrefix: "Lang",
    abstentionNote:
      "No indexed chunks met the relevance threshold. The assistant abstained rather than generating an unsupported claim.",
    citationsEmptyAbstained:
      "No source citations were attached because no indexed passages matched the relevance threshold.",
    citationsEmptyGeneric: "No source citations returned.",
    pageLabel: "Page",
    scoreLabel: "Score",
    networkError: "Unable to reach the server. Please verify the API is running and try again.",
    genericRequestError: "The request could not be completed. Please try again.",
    footerNote:
      "Verbatim raw display text is shown in citations for transparent bilingual verification.",
  },
  ar: {
    pageTitle: "مساعد المستندات ثنائي اللغة (RAG)",
    appTitle: "مساعد المستندات ثنائي اللغة (RAG)",
    appSubtitle: "أسئلة وأجوبة موثقة بالعربية والإنجليزية مع استشهادات دقيقة برقم الصفحة",
    statusChecking: "جارٍ التحقق من حالة الخدمة…",
    statusReady: "الخدمة جاهزة • نموذج اللغة مفعّل",
    statusNoLlm: "الخدمة جاهزة • مفتاح النموذج غير مضبوط",
    statusOffline: "تعذّر التحقق من حالة الخدمة",
    ingestHeading: "رفع وفهرسة المستندات",
    ingestDescription:
      "ارفع ملف PDF باللغة العربية أو الإنجليزية أو ثنائي اللغة لفهرسته والبحث فيه.",
    pdfLabel: "اختر ملف PDF",
    noFileSelected: "لم يتم اختيار ملف PDF بعد",
    pdfHint: "ملفات PDF فقط (.pdf)",
    ingestBtn: "رفع وفهرسة الملف",
    ingestBtnLoading: "جارٍ فهرسة الملف…",
    ingestSelectError: "يرجى اختيار ملف PDF قبل الرفع.",
    ingestTypeError: "يُسمح فقط بملفات PDF بامتداد (.pdf).",
    ingestSuccessTitle: "تمت فهرسة المستند بنجاح",
    ingestDuplicateTitle: "تم تخطي المستند المكرر (مفهرس مسبقاً)",
    ingestFileLabel: "الملف",
    ingestPagesLabel: "الصفحات",
    ingestChunksLabel: "الأجزاء المفهرسة",
    ingestHashLabel: "البصمة (SHA-256)",
    ingestWarningsLabel: "تنبيهات",
    queryHeading: "الأسئلة الموثقة والاستشهادات",
    queryDescription:
      "اطرح سؤالاً بالعربية أو الإنجليزية. تعتمد الإجابات حصراً على المقاطع المفهرسة في المستندات.",
    queryLabel: "سؤالك",
    queryPlaceholder: "اكتب سؤالك حول المستندات المفهرسة بالعربية أو English…",
    topKLabel: "عدد المقاطع (Top-K)",
    queryBtn: "اسأل المساعد",
    queryBtnLoading: "جارٍ البحث وتوليد الإجابة…",
    queryEmptyError: "يرجى كتابة سؤال باللغة العربية أو الإنجليزية.",
    answerHeading: "الإجابة",
    citationsHeading: "المصادر والاستشهادات",
    badgeGrounded: "إجابة موثقة",
    badgeAbstained: "معلومات غير كافية (امتناع آمن)",
    badgeCached: "من الذاكرة المؤقتة",
    langPrefix: "اللغة",
    abstentionNote:
      "لم تستوفِ أي مقاطع مفهرسة عتبة التطابق المطلوبة، لذا امتنع المساعد عن الإجابة لتجنب المعلومات غير الموثقة.",
    citationsEmptyAbstained:
      "لا توجد استشهادات مرفقة لأن أي مقطع مفهرس لم يتجاوز عتبة التطابق المطلوبة.",
    citationsEmptyGeneric: "لم يتم إرجاع استشهادات.",
    pageLabel: "صفحة",
    scoreLabel: "التطابق",
    networkError: "تعذّر الاتصال بالخادم. يرجى التأكد من تشغيل الخدمة والمحاولة مجدداً.",
    genericRequestError: "تعذّر إكمال الطلب. يرجى المحاولة مرة أخرى.",
    footerNote:
      "تُعرض النصوص الأصلية كما وردت في المستند داخل الاستشهادات للتحقق الشفاف باللغتين.",
  },
};

const state = {
  lang: "en",
  isIngesting: false,
  isQuerying: false,
  health: null,
  lastIngest: null,
  lastIngestError: null,
  lastQueryResponse: null,
  lastQueryError: null,
};

const elements = {};

function t(key) {
  const dict = TRANSLATIONS[state.lang] || TRANSLATIONS.en;
  return dict[key] || TRANSLATIONS.en[key] || key;
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) {
    return "";
  }
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function isLikelyPdfFile(file) {
  if (!file) {
    return false;
  }
  const hasPdfExtension =
    typeof file.name === "string" && file.name.trim().toLowerCase().endsWith(".pdf");
  const hasPdfMime =
    !file.type ||
    file.type.toLowerCase() === "application/pdf" ||
    file.type.toLowerCase() === "application/x-pdf";
  return hasPdfExtension && hasPdfMime;
}

function extractSafeErrorMessage(payload, fallbackMessage) {
  if (payload && typeof payload === "object") {
    if (typeof payload.detail === "string" && payload.detail.trim()) {
      const cleaned = payload.detail.trim();
      if (!cleaned.includes("Traceback (most recent call last)")) {
        return cleaned.slice(0, 300);
      }
    } else if (Array.isArray(payload.detail) && payload.detail.length > 0) {
      const first = payload.detail[0];
      if (first && typeof first.msg === "string" && first.msg.trim()) {
        return first.msg.trim().slice(0, 300);
      }
    }
  }
  return fallbackMessage;
}

async function parseJsonSafely(response) {
  const contentType = response.headers.get("content-type") || "";
  if (!contentType.includes("application/json")) {
    return null;
  }
  try {
    return await response.json();
  } catch {
    return null;
  }
}

function setLanguage(lang) {
  state.lang = lang === "ar" ? "ar" : "en";
  const dir = state.lang === "ar" ? "rtl" : "ltr";

  document.documentElement.lang = state.lang;
  document.documentElement.dir = dir;
  document.title = t("pageTitle");

  const translatableNodes = document.querySelectorAll("[data-i18n]");
  for (const node of translatableNodes) {
    const key = node.getAttribute("data-i18n");
    if (key) {
      node.textContent = t(key);
    }
  }

  elements.queryInput.placeholder = t("queryPlaceholder");
  updateSelectedFileLabel();
  updateButtonStates();
  renderHealthStatus();

  if (state.lastIngest) {
    renderIngestSuccess(state.lastIngest);
  } else if (state.lastIngestError) {
    renderIngestError(state.lastIngestError);
  }

  if (state.lastQueryResponse) {
    renderQueryResponse(state.lastQueryResponse);
  }
  if (state.lastQueryError) {
    renderQueryError(state.lastQueryError);
  }

  const isAr = state.lang === "ar";
  elements.langEnBtn.classList.toggle("is-active", !isAr);
  elements.langEnBtn.setAttribute("aria-pressed", String(!isAr));
  elements.langArBtn.classList.toggle("is-active", isAr);
  elements.langArBtn.setAttribute("aria-pressed", String(isAr));
}

function updateSelectedFileLabel() {
  const selectedFile = elements.fileInput.files && elements.fileInput.files[0];
  if (selectedFile) {
    const sizeText = formatBytes(selectedFile.size);
    elements.fileSelectedName.textContent = sizeText
      ? `${selectedFile.name} (${sizeText})`
      : selectedFile.name;
  } else {
    elements.fileSelectedName.textContent = t("noFileSelected");
  }
}

function updateButtonStates() {
  elements.ingestSubmitBtn.disabled = state.isIngesting;
  elements.ingestSubmitBtn.classList.toggle("is-loading", state.isIngesting);
  elements.ingestSubmitBtn.setAttribute("aria-busy", String(state.isIngesting));
  elements.fileInput.disabled = state.isIngesting;
  elements.ingestBtnLabel.textContent = state.isIngesting
    ? t("ingestBtnLoading")
    : t("ingestBtn");

  elements.querySubmitBtn.disabled = state.isQuerying;
  elements.querySubmitBtn.classList.toggle("is-loading", state.isQuerying);
  elements.querySubmitBtn.setAttribute("aria-busy", String(state.isQuerying));
  elements.queryInput.disabled = state.isQuerying;
  elements.topKSelect.disabled = state.isQuerying;
  elements.queryBtnLabel.textContent = state.isQuerying
    ? t("queryBtnLoading")
    : t("queryBtn");
}

function renderHealthStatus() {
  elements.serviceStatus.className = "status-pill";
  if (state.health === null) {
    elements.serviceStatus.classList.add("status-pill--neutral");
    elements.serviceStatusText.textContent = t("statusChecking");
    return;
  }
  if (state.health.ok) {
    if (state.health.llmConfigured) {
      elements.serviceStatus.classList.add("status-pill--ok");
      elements.serviceStatusText.textContent = t("statusReady");
    } else {
      elements.serviceStatus.classList.add("status-pill--warn");
      elements.serviceStatusText.textContent = t("statusNoLlm");
    }
    return;
  }
  elements.serviceStatus.classList.add("status-pill--warn");
  elements.serviceStatusText.textContent = t("statusOffline");
}

async function fetchHealthStatus() {
  try {
    const response = await fetch("/api/v1/health", {
      method: "GET",
      headers: { Accept: "application/json" },
    });
    if (!response.ok) {
      state.health = { ok: false, llmConfigured: false };
      renderHealthStatus();
      return;
    }
    const payload = await parseJsonSafely(response);
    state.health = {
      ok: Boolean(payload && payload.status === "ok"),
      llmConfigured: Boolean(payload && payload.llm_configured),
    };
  } catch {
    state.health = { ok: false, llmConfigured: false };
  }
  renderHealthStatus();
}

function renderIngestSuccess(data) {
  const doc = data && data.document ? data.document : {};
  const isDuplicate = Boolean(data && data.is_duplicate);

  elements.ingestFeedback.className = isDuplicate
    ? "feedback-box feedback-box--info"
    : "feedback-box feedback-box--success";

  const fragment = document.createDocumentFragment();

  const titleEl = document.createElement("p");
  titleEl.className = "feedback-title";
  titleEl.textContent = isDuplicate
    ? t("ingestDuplicateTitle")
    : t("ingestSuccessTitle");
  fragment.appendChild(titleEl);

  const fileLine = document.createElement("p");
  fileLine.className = "feedback-meta";
  fileLine.setAttribute("dir", "auto");
  fileLine.textContent = `${t("ingestFileLabel")}: ${doc.filename || ""}`;
  fragment.appendChild(fileLine);

  const statsLine = document.createElement("p");
  statsLine.className = "feedback-meta";
  const pageCount = Number.isInteger(doc.page_count) ? doc.page_count : 0;
  const chunkCount = Number.isInteger(doc.chunk_count) ? doc.chunk_count : 0;
  statsLine.textContent =
    `${t("ingestPagesLabel")}: ${pageCount} • ${t("ingestChunksLabel")}: ${chunkCount}`;
  fragment.appendChild(statsLine);

  if (typeof doc.sha256 === "string" && doc.sha256.length >= 12) {
    const hashLine = document.createElement("p");
    hashLine.className = "feedback-meta";
    hashLine.textContent = `${t("ingestHashLabel")}: ${doc.sha256.slice(0, 12)}…`;
    fragment.appendChild(hashLine);
  }

  if (Array.isArray(doc.warnings) && doc.warnings.length > 0) {
    const warningsTitle = document.createElement("p");
    warningsTitle.className = "feedback-meta";
    warningsTitle.textContent = `${t("ingestWarningsLabel")}:`;
    fragment.appendChild(warningsTitle);

    const list = document.createElement("ul");
    list.className = "feedback-list";
    for (const warning of doc.warnings) {
      const item = document.createElement("li");
      item.setAttribute("dir", "auto");
      item.textContent = String(warning);
      list.appendChild(item);
    }
    fragment.appendChild(list);
  }

  elements.ingestFeedback.replaceChildren(fragment);
}

function renderIngestError(message) {
  elements.ingestFeedback.className = "feedback-box feedback-box--error";
  const p = document.createElement("p");
  p.className = "feedback-title";
  p.setAttribute("dir", "auto");
  p.textContent = message;
  elements.ingestFeedback.replaceChildren(p);
}

function clearQueryError() {
  state.lastQueryError = null;
  elements.queryError.className = "feedback-box feedback-box--error is-hidden";
  elements.queryError.replaceChildren();
}

function renderQueryError(message) {
  elements.queryError.className = "feedback-box feedback-box--error";
  const p = document.createElement("p");
  p.className = "feedback-title";
  p.setAttribute("dir", "auto");
  p.textContent = message;
  elements.queryError.replaceChildren(p);
}

function createBadge(text, modifierClass) {
  const badge = document.createElement("span");
  badge.className = `badge ${modifierClass}`;
  badge.textContent = text;
  return badge;
}

function buildCitationCard(citation, index) {
  const item = document.createElement("li");
  item.className = "citation-card";

  const meta = document.createElement("div");
  meta.className = "citation-meta";

  const idxBadge = document.createElement("span");
  idxBadge.className = "citation-index";
  idxBadge.textContent = `[${index + 1}]`;
  meta.appendChild(idxBadge);

  const fileEl = document.createElement("span");
  fileEl.className = "citation-filename";
  fileEl.setAttribute("dir", "auto");
  fileEl.textContent = String(citation.source_filename || "");
  meta.appendChild(fileEl);

  const pageEl = document.createElement("span");
  pageEl.className = "citation-tag";
  pageEl.textContent = `${t("pageLabel")} ${citation.page}`;
  meta.appendChild(pageEl);

  const scoreValue =
    typeof citation.score === "number" && Number.isFinite(citation.score)
      ? citation.score.toFixed(3)
      : "0.000";
  const scoreEl = document.createElement("span");
  scoreEl.className = "citation-tag citation-score";
  scoreEl.textContent = `${t("scoreLabel")}: ${scoreValue}`;
  meta.appendChild(scoreEl);

  item.appendChild(meta);

  // Render verbatim raw display text using textContent and dir="auto" for RTL/LTR fidelity.
  const snippetEl = document.createElement("blockquote");
  snippetEl.className = "citation-snippet";
  snippetEl.setAttribute("dir", "auto");
  snippetEl.textContent = String(citation.snippet || "");
  item.appendChild(snippetEl);

  return item;
}

function renderQueryResponse(data) {
  const grounded = Boolean(data && data.grounded);
  const cached = Boolean(data && data.cached);
  const language = data && typeof data.language === "string" ? data.language.toUpperCase() : "";
  const citations = Array.isArray(data && data.citations) ? data.citations : [];

  elements.answerSection.classList.remove("is-hidden");

  // Status badges
  const badgeFragment = document.createDocumentFragment();
  badgeFragment.appendChild(
    createBadge(
      grounded ? t("badgeGrounded") : t("badgeAbstained"),
      grounded ? "badge--grounded" : "badge--abstained"
    )
  );
  if (language) {
    badgeFragment.appendChild(
      createBadge(`${t("langPrefix")}: ${language}`, "badge--neutral")
    );
  }
  if (cached) {
    badgeFragment.appendChild(createBadge(t("badgeCached"), "badge--cached"));
  }
  elements.answerBadges.replaceChildren(badgeFragment);

  // Answer card
  elements.answerCard.classList.toggle("answer-card--abstained", !grounded);
  elements.answerText.textContent = String((data && data.answer) || "");

  if (!grounded) {
    elements.abstentionNote.textContent = t("abstentionNote");
    elements.abstentionNote.classList.remove("is-hidden");
  } else {
    elements.abstentionNote.textContent = "";
    elements.abstentionNote.classList.add("is-hidden");
  }

  // Citations list
  elements.citationsCount.textContent = String(citations.length);
  if (citations.length === 0) {
    elements.citationsList.replaceChildren();
    elements.citationsEmpty.textContent = grounded
      ? t("citationsEmptyGeneric")
      : t("citationsEmptyAbstained");
    elements.citationsEmpty.classList.remove("is-hidden");
  } else {
    elements.citationsEmpty.classList.add("is-hidden");
    const listFragment = document.createDocumentFragment();
    citations.forEach((citation, index) => {
      listFragment.appendChild(buildCitationCard(citation, index));
    });
    elements.citationsList.replaceChildren(listFragment);
  }
}

async function handleIngestSubmit(event) {
  event.preventDefault();
  if (state.isIngesting) {
    return;
  }

  const file = elements.fileInput.files && elements.fileInput.files[0];
  if (!file) {
    state.lastIngest = null;
    state.lastIngestError = t("ingestSelectError");
    renderIngestError(state.lastIngestError);
    return;
  }

  if (!isLikelyPdfFile(file)) {
    state.lastIngest = null;
    state.lastIngestError = t("ingestTypeError");
    renderIngestError(state.lastIngestError);
    return;
  }

  state.isIngesting = true;
  state.lastIngest = null;
  state.lastIngestError = null;
  updateButtonStates();

  try {
    const formData = new FormData();
    formData.append("file", file);

    const response = await fetch("/api/v1/ingest", {
      method: "POST",
      body: formData,
    });
    const payload = await parseJsonSafely(response);

    if (!response.ok) {
      state.lastIngestError = extractSafeErrorMessage(payload, t("genericRequestError"));
      renderIngestError(state.lastIngestError);
      return;
    }

    state.lastIngest = payload;
    renderIngestSuccess(payload);
  } catch {
    state.lastIngestError = t("networkError");
    renderIngestError(state.lastIngestError);
  } finally {
    state.isIngesting = false;
    updateButtonStates();
  }
}

async function handleQuerySubmit(event) {
  event.preventDefault();
  if (state.isQuerying) {
    return;
  }

  const rawQuery = elements.queryInput.value.trim();
  if (!rawQuery) {
    state.lastQueryError = t("queryEmptyError");
    renderQueryError(state.lastQueryError);
    return;
  }

  const parsedTopK = Number.parseInt(elements.topKSelect.value, 10);
  const boundedTopK = Number.isInteger(parsedTopK)
    ? Math.min(20, Math.max(1, parsedTopK))
    : 5;

  state.isQuerying = true;
  clearQueryError();
  updateButtonStates();

  try {
    const response = await fetch("/api/v1/query", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
      },
      body: JSON.stringify({
        query: rawQuery,
        top_k: boundedTopK,
      }),
    });
    const payload = await parseJsonSafely(response);

    if (!response.ok) {
      state.lastQueryError = extractSafeErrorMessage(payload, t("genericRequestError"));
      renderQueryError(state.lastQueryError);
      return;
    }

    state.lastQueryResponse = payload;
    renderQueryResponse(payload);
  } catch {
    state.lastQueryError = t("networkError");
    renderQueryError(state.lastQueryError);
  } finally {
    state.isQuerying = false;
    updateButtonStates();
  }
}

function init() {
  elements.langEnBtn = document.getElementById("lang-en-btn");
  elements.langArBtn = document.getElementById("lang-ar-btn");
  elements.serviceStatus = document.getElementById("service-status");
  elements.serviceStatusText = document.getElementById("service-status-text");

  elements.ingestForm = document.getElementById("ingest-form");
  elements.fileInput = document.getElementById("pdf-file-input");
  elements.fileSelectedName = document.getElementById("file-selected-name");
  elements.ingestSubmitBtn = document.getElementById("ingest-submit-btn");
  elements.ingestBtnLabel = document.getElementById("ingest-btn-label");
  elements.ingestFeedback = document.getElementById("ingest-feedback");

  elements.queryForm = document.getElementById("query-form");
  elements.queryInput = document.getElementById("query-input");
  elements.topKSelect = document.getElementById("top-k-select");
  elements.querySubmitBtn = document.getElementById("query-submit-btn");
  elements.queryBtnLabel = document.getElementById("query-btn-label");
  elements.queryError = document.getElementById("query-error");

  elements.answerSection = document.getElementById("answer-section");
  elements.answerBadges = document.getElementById("answer-badges");
  elements.answerCard = document.getElementById("answer-card");
  elements.answerText = document.getElementById("answer-text");
  elements.abstentionNote = document.getElementById("abstention-note");
  elements.citationsCount = document.getElementById("citations-count");
  elements.citationsEmpty = document.getElementById("citations-empty");
  elements.citationsList = document.getElementById("citations-list");

  elements.langEnBtn.addEventListener("click", () => setLanguage("en"));
  elements.langArBtn.addEventListener("click", () => setLanguage("ar"));

  elements.fileInput.addEventListener("change", updateSelectedFileLabel);
  elements.ingestForm.addEventListener("submit", handleIngestSubmit);

  elements.queryForm.addEventListener("submit", handleQuerySubmit);
  elements.queryInput.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      elements.queryForm.requestSubmit();
    }
  });

  setLanguage("en");
  fetchHealthStatus();
}

document.addEventListener("DOMContentLoaded", init);
