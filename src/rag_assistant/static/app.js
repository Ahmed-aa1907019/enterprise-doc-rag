"use strict";

/**
 * Bilingual Arabic (RTL) / English (LTR) Document Assistant UI controller.
 *
 * Security: All untrusted server data (answers, filenames, snippets, warnings, errors)
 * is rendered exclusively via textContent and DOM element APIs to prevent DOM-based XSS.
 * Performance: Zero external libraries; in-flight locks disable controls while busy.
 */

const TRANSLATIONS = {
  en: {
    pageTitle: "Bilingual Document Assistant",
    appTitle: "Bilingual Document Assistant",
    appSubtitle:
      "Ask questions about Arabic & English PDFs and verify every answer against its source page.",
    statusChecking: "Checking…",
    statusReady: "Ready",
    statusNoLlm: "API key missing",
    statusOffline: "Unavailable",
    step1Short: "Upload a PDF",
    step2Short: "Ask a question",
    step3Short: "Read answer & sources",
    ingestHeading: "Upload PDF",
    ingestDescription: "Add an Arabic, English, or bilingual PDF to search through it.",
    pdfLabel: "Document file",
    noFileSelected: "No PDF file selected",
    pdfHint: "PDF files only (.pdf)",
    ingestBtn: "Upload & Index PDF",
    ingestBtnLoading: "Indexing…",
    ingestBusyNote: "Reading and preparing your PDF…",
    ingestSelectError: "Please choose a PDF file before uploading.",
    ingestTypeError: "Only PDF files (.pdf) are supported.",
    ingestSuccessTitle: "Ready to search",
    ingestDuplicateTitle: "Already added",
    pagesSingular: "page",
    pagesPlural: "pages",
    queryHeading: "Ask a Question",
    queryDescription:
      "Write your question in Arabic or English. Answers stay grounded in your uploaded documents.",
    searchScopeNote: "Search covers all documents you uploaded.",
    docScopeLabel: "Search in",
    docScopeAll: "All documents",
    deleteDocBtn: "Remove document",
    deleteDocLoading: "Removing…",
    deleteDocConfirm: 'Remove "{filename}" from the index? You can upload it again anytime.',
    deleteDocSuccess: 'Removed "{filename}" from the index.',
    queryLabel: "Your question",
    queryPlaceholder: "Ask about your uploaded PDFs in English or العربية…",
    sampleLabel: "Try an example:",
    sampleQuestions: [
      "What is this document about and who wrote it?",
      "Who are the main people or organizations mentioned?",
      "What is the most important event or decision in it?",
    ],
    topKLabel: "Sources used per answer",
    topKHint: "5 works well for most questions.",
    clearQueryBtn: "New question",
    queryBtn: "Ask",
    queryBtnLoading: "Asking…",
    queryBusyNote: "Searching your documents and writing an answer…",
    queryEmptyError: "Please enter a question in Arabic or English.",
    answerHeading: "Answer",
    copyAnswerBtn: "Copy answer",
    copyAnswerCopied: "Copied!",
    copyAnswerFailed: "Copy failed",
    citationsHeading: "Sources",
    citationShowMore: "Show more",
    citationShowLess: "Show less",
    abstentionNote:
      "Your uploaded documents do not contain enough relevant information to answer this question.",
    citationsEmptyAbstained: "No matching source passages were found in the uploaded documents.",
    citationsEmptyGeneric: "No source excerpts returned.",
    pageLabel: "Page",
    networkError: "Unable to reach the server. Please make sure the service is running.",
    genericRequestError: "The request could not be completed. Please try again.",
    footerNote:
      "Exact document excerpts are shown alongside each answer for transparent verification.",
  },
  ar: {
    pageTitle: "مساعد المستندات ثنائي اللغة",
    appTitle: "مساعد المستندات ثنائي اللغة",
    appSubtitle:
      "اطرح أسئلتك حول ملفات PDF بالعربية أو الإنجليزية وتحقّق من كل إجابة من صفحتها الأصلية.",
    statusChecking: "جارٍ التحقق…",
    statusReady: "جاهز",
    statusNoLlm: "مفتاح النموذج غير مضبوط",
    statusOffline: "غير متاح",
    step1Short: "رفع مستند PDF",
    step2Short: "اطرح سؤالك",
    step3Short: "اقرأ الإجابة والمصادر",
    ingestHeading: "رفع مستند PDF",
    ingestDescription: "أضف ملف PDF بالعربية أو الإنجليزية أو ثنائي اللغة للبحث فيه.",
    pdfLabel: "ملف المستند",
    noFileSelected: "لم يتم اختيار ملف PDF بعد",
    pdfHint: "ملفات PDF فقط (.pdf)",
    ingestBtn: "رفع وفهرسة الملف",
    ingestBtnLoading: "جارٍ الفهرسة…",
    ingestBusyNote: "جارٍ قراءة ملف PDF وتجهيزه للبحث…",
    ingestSelectError: "يرجى اختيار ملف PDF قبل الرفع.",
    ingestTypeError: "يُسمح فقط بملفات PDF بامتداد (.pdf).",
    ingestSuccessTitle: "جاهز للبحث",
    ingestDuplicateTitle: "مُضاف مسبقاً",
    pagesSingular: "صفحة",
    pagesPlural: "صفحة",
    queryHeading: "اطرح سؤالك",
    queryDescription:
      "اكتب سؤالك بالعربية أو الإنجليزية. تعتمد الإجابات حصراً على المستندات التي رفعتها.",
    searchScopeNote: "يشمل البحث جميع المستندات التي رفعتها.",
    docScopeLabel: "نطاق البحث",
    docScopeAll: "كل المستندات",
    deleteDocBtn: "حذف المستند",
    deleteDocLoading: "جارٍ الحذف…",
    deleteDocConfirm: 'هل تريد حذف "{filename}" من الفهرس؟ يمكنك رفعه مجدداً في أي وقت.',
    deleteDocSuccess: 'تم حذف "{filename}" من الفهرس.',
    queryLabel: "سؤالك",
    queryPlaceholder: "اكتب سؤالك حول المستندات المرفوعة بالعربية أو English…",
    sampleLabel: "جرّب مثالاً سريعاً:",
    sampleQuestions: [
      "ما موضوع هذا المستند ومن كتبه؟",
      "من أهم الأشخاص أو الجهات المذكورة فيه؟",
      "ما أهم حدث أو قرار ورد في المستند؟",
    ],
    topKLabel: "عدد المصادر المستخدمة في الإجابة",
    topKHint: "القيمة 5 مناسبة لمعظم الأسئلة.",
    clearQueryBtn: "سؤال جديد",
    queryBtn: "اسأل",
    queryBtnLoading: "جارٍ البحث…",
    queryBusyNote: "جارٍ البحث في مستنداتك وصياغة الإجابة…",
    queryEmptyError: "يرجى كتابة سؤال باللغة العربية أو الإنجليزية.",
    answerHeading: "الإجابة",
    copyAnswerBtn: "نسخ الإجابة",
    copyAnswerCopied: "تم النسخ!",
    copyAnswerFailed: "تعذّر النسخ",
    citationsHeading: "المصادر",
    citationShowMore: "عرض المزيد",
    citationShowLess: "عرض أقل",
    abstentionNote: "لا تحتوي المستندات المرفوعة على معلومات كافية للإجابة عن هذا السؤال.",
    citationsEmptyAbstained: "لم يتم العثور على مقاطع مطابقة في المستندات المرفوعة.",
    citationsEmptyGeneric: "لم يتم إرجاع مقاطع مصدرية.",
    pageLabel: "صفحة",
    networkError: "تعذّر الاتصال بالخادم. يرجى التأكد من تشغيل الخدمة.",
    genericRequestError: "تعذّر إكمال الطلب. يرجى المحاولة مرة أخرى.",
    footerNote: "تُعرض المقتطفات الأصلية من المستند بجانب كل إجابة للتحقق المباشر.",
  },
};

const _LOW_TEXT_WARNING_RE = /^Pages \[([^\]]+)\] contain little or no selectable text/i;
const _BROKEN_FONT_WARNING_RE = /^Pages \[([^\]]+)\] contain unmapped or corrupted font glyphs/i;
const _COLLAPSED_SNIPPET_CHARS = 180;

const state = {
  lang: "en",
  isIngesting: false,
  isQuerying: false,
  isDeletingDoc: false,
  health: null,
  documents: [],
  lastIngest: null,
  lastIngestError: null,
  lastDeleteFilename: null,
  lastDeleteError: null,
  lastQueryResponse: null,
  lastQueryError: null,
  copyResetTimer: null,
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

function stripMarkdownForDisplay(rawText) {
  let text = String(rawText || "");
  text = text.replace(/^[ \t]{0,3}#{1,6}[ \t]+/gm, "");
  text = text.replace(/^([ \t]*)\*[ \t]+/gm, "$1- ");
  for (let i = 0; i < 3; i += 1) {
    const next = text.replace(/\*\*(.+?)\*\*|__(.+?)__/gs, (_, a, b) => a || b || "");
    if (next === text) {
      break;
    }
    text = next;
  }
  text = text.replace(/(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)/g, "$1");
  text = text.replace(/`([^`]+)`/g, "$1");
  text = text.replace(/\*\*/g, "");
  return text.trim();
}

function buildCollapsedExcerpt(fullText, maxChars) {
  const cleaned = String(fullText || "").trim();
  if (cleaned.length <= maxChars) {
    return cleaned;
  }
  let cut = cleaned.slice(0, maxChars).trimEnd();
  const lastSpace = cut.lastIndexOf(" ");
  if (lastSpace >= Math.floor(maxChars / 2)) {
    cut = cut.slice(0, lastSpace).trimEnd();
  }
  return `${cut}…`;
}

function parseOrderedPages(rawPagesCsv) {
  const pages = String(rawPagesCsv)
    .split(",")
    .map((p) => p.trim())
    .filter(Boolean);
  const maxShown = 6;
  const truncated = pages.length > maxShown;
  const shown = truncated ? pages.slice(0, 5) : pages;
  return {
    shownText: shown.join(", "),
    total: pages.length,
    truncated,
  };
}

function createLtrBdi(text) {
  const bdi = document.createElement("bdi");
  bdi.setAttribute("dir", "ltr");
  bdi.textContent = text;
  return bdi;
}

/**
 * Build an XSS-safe warning <li> whose page numbers are wrapped in <bdi dir="ltr">
 * so ascending order (e.g. 1, 2, 3, 4, 5) is never scrambled in Arabic RTL prose.
 */
function buildWarningListItem(rawWarning) {
  const item = document.createElement("li");
  const text = String(rawWarning || "").trim();

  const lowTextMatch = _LOW_TEXT_WARNING_RE.exec(text);
  if (lowTextMatch) {
    const summary = parseOrderedPages(lowTextMatch[1]);
    if (state.lang === "ar") {
      if (summary.truncated) {
        item.appendChild(
          document.createTextNode(`صفحات بدون نص قابل للقراءة (${summary.total} صفحة، مثل: `)
        );
        item.appendChild(createLtrBdi(`${summary.shownText}…`));
        item.appendChild(document.createTextNode(") — غالباً فارغة أو مصوّرة."));
      } else {
        item.appendChild(document.createTextNode("صفحات بدون نص قابل للقراءة ("));
        item.appendChild(createLtrBdi(summary.shownText));
        item.appendChild(document.createTextNode(") — فارغة أو مصوّرة."));
      }
      return item;
    }

    if (summary.truncated) {
      item.appendChild(document.createTextNode(`${summary.total} pages (e.g. `));
      item.appendChild(createLtrBdi(`${summary.shownText}…`));
      item.appendChild(
        document.createTextNode(") had little or no selectable text and were skipped.")
      );
    } else {
      item.appendChild(document.createTextNode("Pages "));
      item.appendChild(createLtrBdi(summary.shownText));
      item.appendChild(
        document.createTextNode(" had little or no selectable text (blank or scanned).")
      );
    }
    return item;
  }

  const brokenFontMatch = _BROKEN_FONT_WARNING_RE.exec(text);
  if (brokenFontMatch) {
    const summary = parseOrderedPages(brokenFontMatch[1]);
    if (state.lang === "ar") {
      item.appendChild(document.createTextNode("صفحات ذات خطوط غير قابلة للاستخراج ("));
      item.appendChild(createLtrBdi(summary.shownText));
      item.appendChild(document.createTextNode(")."));
    } else {
      item.appendChild(document.createTextNode("Pages "));
      item.appendChild(createLtrBdi(summary.shownText));
      item.appendChild(document.createTextNode(" contain unreadable font encoding."));
    }
    return item;
  }

  item.setAttribute("dir", "auto");
  item.textContent = text;
  return item;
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

function renderSampleChips() {
  const samples = t("sampleQuestions");
  elements.sampleChipButtons.forEach((btn, idx) => {
    const sampleText = Array.isArray(samples) && samples[idx] ? samples[idx] : "";
    btn.textContent = sampleText;
    btn.disabled = state.isQuerying;
  });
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
  renderSampleChips();
  renderDocumentScopeOptions();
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
  renderDocScopeFeedback();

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
  elements.ingestBusy.classList.toggle("is-hidden", !state.isIngesting);

  const queryLocked = state.isQuerying || state.isDeletingDoc;
  elements.querySubmitBtn.disabled = queryLocked;
  elements.querySubmitBtn.classList.toggle("is-loading", state.isQuerying);
  elements.querySubmitBtn.setAttribute("aria-busy", String(state.isQuerying));
  elements.clearQueryBtn.disabled = queryLocked;
  elements.queryInput.disabled = queryLocked;
  elements.docScopeSelect.disabled = queryLocked;
  elements.topKSelect.disabled = queryLocked;
  elements.queryBtnLabel.textContent = state.isQuerying
    ? t("queryBtnLoading")
    : t("queryBtn");
  elements.queryBusy.classList.toggle("is-hidden", !state.isQuerying);

  elements.sampleChipButtons.forEach((btn) => {
    btn.disabled = queryLocked;
  });

  updateDeleteButtonState();
}

function updateDeleteButtonState() {
  if (!elements.deleteDocBtn || !elements.docScopeSelect) {
    return;
  }
  const hasSelectedDoc = Boolean(elements.docScopeSelect.value.trim());
  elements.deleteDocBtn.classList.toggle("is-hidden", !hasSelectedDoc);
  elements.deleteDocBtn.disabled = !hasSelectedDoc || state.isDeletingDoc || state.isQuerying;
  elements.deleteDocBtn.setAttribute("aria-busy", String(state.isDeletingDoc));
  if (elements.deleteDocLabel) {
    elements.deleteDocLabel.textContent = state.isDeletingDoc
      ? t("deleteDocLoading")
      : t("deleteDocBtn");
  }
}

function clearDocScopeFeedback() {
  state.lastDeleteFilename = null;
  state.lastDeleteError = null;
  if (elements.docScopeFeedback) {
    elements.docScopeFeedback.className = "scope-feedback is-hidden";
    elements.docScopeFeedback.textContent = "";
  }
}

function renderDocScopeFeedback() {
  if (!elements.docScopeFeedback) {
    return;
  }
  if (state.lastDeleteError) {
    elements.docScopeFeedback.className = "scope-feedback scope-feedback--error";
    elements.docScopeFeedback.setAttribute("dir", "auto");
    elements.docScopeFeedback.textContent = state.lastDeleteError;
    return;
  }
  if (state.lastDeleteFilename) {
    elements.docScopeFeedback.className = "scope-feedback scope-feedback--success";
    elements.docScopeFeedback.setAttribute("dir", "auto");
    elements.docScopeFeedback.textContent = t("deleteDocSuccess").replace(
      "{filename}",
      state.lastDeleteFilename
    );
    return;
  }
  elements.docScopeFeedback.className = "scope-feedback is-hidden";
  elements.docScopeFeedback.textContent = "";
}

function renderHealthStatus() {
  elements.serviceStatus.className = "status-indicator";
  if (state.health === null) {
    elements.serviceStatus.classList.add("status-indicator--neutral");
    elements.serviceStatusText.textContent = t("statusChecking");
    return;
  }
  if (state.health.ok) {
    if (state.health.llmConfigured) {
      elements.serviceStatus.classList.add("status-indicator--ok");
      elements.serviceStatusText.textContent = t("statusReady");
    } else {
      elements.serviceStatus.classList.add("status-indicator--warn");
      elements.serviceStatusText.textContent = t("statusNoLlm");
    }
    return;
  }
  elements.serviceStatus.classList.add("status-indicator--warn");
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

function renderDocumentScopeOptions() {
  if (!elements.docScopeSelect) {
    return;
  }
  const previousValue = elements.docScopeSelect.value || "";
  const fragment = document.createDocumentFragment();

  const allOption = document.createElement("option");
  allOption.value = "";
  allOption.textContent = t("docScopeAll");
  fragment.appendChild(allOption);

  let foundPrevious = false;
  for (const doc of state.documents) {
    if (!doc || typeof doc.doc_id !== "string" || !doc.doc_id) {
      continue;
    }
    const opt = document.createElement("option");
    opt.value = doc.doc_id;
    opt.textContent = String(doc.filename || doc.doc_id);
    if (doc.doc_id === previousValue) {
      foundPrevious = true;
    }
    fragment.appendChild(opt);
  }

  elements.docScopeSelect.replaceChildren(fragment);
  elements.docScopeSelect.value = foundPrevious ? previousValue : "";
  updateDeleteButtonState();
}

async function fetchIndexedDocuments() {
  try {
    const response = await fetch("/api/v1/documents", {
      method: "GET",
      headers: { Accept: "application/json" },
    });
    if (!response.ok) {
      return;
    }
    const payload = await parseJsonSafely(response);
    if (payload && Array.isArray(payload.documents)) {
      state.documents = payload.documents;
      renderDocumentScopeOptions();
    }
  } catch {
    // Keep existing options if list fetch fails transiently.
  }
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

  const pageCount = Number.isInteger(doc.page_count) ? doc.page_count : 0;
  const pageWord = pageCount === 1 ? t("pagesSingular") : t("pagesPlural");
  const summaryLine = document.createElement("p");
  summaryLine.className = "feedback-meta";
  const fileSpan = document.createElement("bdi");
  fileSpan.setAttribute("dir", "auto");
  fileSpan.textContent = String(doc.filename || "");
  summaryLine.appendChild(fileSpan);
  summaryLine.appendChild(document.createTextNode(` • ${pageCount} ${pageWord}`));
  fragment.appendChild(summaryLine);

  if (Array.isArray(doc.warnings) && doc.warnings.length > 0) {
    const list = document.createElement("ul");
    list.className = "feedback-list";
    for (const warning of doc.warnings) {
      list.appendChild(buildWarningListItem(warning));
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

function resetQuestionWorkspace() {
  if (state.isQuerying) {
    return;
  }
  elements.queryInput.value = "";
  clearQueryError();
  state.lastQueryResponse = null;
  elements.answerSection.classList.add("is-hidden");
  elements.answerText.textContent = "";
  elements.citationsList.replaceChildren();
  elements.copyAnswerLabel.textContent = t("copyAnswerBtn");
  elements.queryInput.focus();
}

async function handleCopyAnswer() {
  const answerText = (elements.answerText.textContent || "").trim();
  if (!answerText) {
    return;
  }

  if (state.copyResetTimer !== null) {
    window.clearTimeout(state.copyResetTimer);
    state.copyResetTimer = null;
  }

  let copied = false;
  try {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      await navigator.clipboard.writeText(answerText);
      copied = true;
    }
  } catch {
    copied = false;
  }

  elements.copyAnswerLabel.textContent = copied ? t("copyAnswerCopied") : t("copyAnswerFailed");
  state.copyResetTimer = window.setTimeout(() => {
    elements.copyAnswerLabel.textContent = t("copyAnswerBtn");
    state.copyResetTimer = null;
  }, 1800);
}

function formatMatchPercent(score) {
  if (typeof score !== "number" || !Number.isFinite(score)) {
    return null;
  }
  const clamped = Math.max(0, Math.min(1, score));
  return `${Math.round(clamped * 100)}%`;
}

function buildCitationCard(citation, index) {
  const item = document.createElement("li");
  item.className = "citation-card";

  const meta = document.createElement("div");
  meta.className = "citation-meta";

  const idxLabel = document.createElement("span");
  idxLabel.className = "citation-index";
  idxLabel.textContent = `[${index + 1}]`;
  meta.appendChild(idxLabel);

  const fileEl = document.createElement("span");
  fileEl.className = "citation-filename";
  fileEl.setAttribute("dir", "auto");
  fileEl.textContent = String(citation.source_filename || "");
  meta.appendChild(fileEl);

  const pageEl = document.createElement("span");
  pageEl.className = "citation-meta-item";
  pageEl.textContent = `· ${t("pageLabel")} ${citation.page}`;
  meta.appendChild(pageEl);

  const matchPercent = formatMatchPercent(citation.score);
  if (matchPercent !== null) {
    const scoreEl = document.createElement("span");
    scoreEl.className = "citation-meta-item citation-match";
    scoreEl.textContent = `· ${matchPercent}`;
    meta.appendChild(scoreEl);
  }

  item.appendChild(meta);

  // Use full chunk display text when available; only show expand toggle when more text exists.
  const snippetText = String(citation.snippet || "").trim();
  const fullText = String(citation.full_text || snippetText).trim();
  const collapsedText =
    fullText.length > _COLLAPSED_SNIPPET_CHARS
      ? buildCollapsedExcerpt(fullText, _COLLAPSED_SNIPPET_CHARS)
      : fullText;
  const canExpand = fullText.length > collapsedText.length;

  const snippetEl = document.createElement("blockquote");
  snippetEl.className = "citation-snippet";
  snippetEl.setAttribute("dir", "auto");
  snippetEl.textContent = canExpand ? collapsedText : fullText;
  item.appendChild(snippetEl);

  if (canExpand) {
    const toggleBtn = document.createElement("button");
    toggleBtn.type = "button";
    toggleBtn.className = "citation-toggle";
    toggleBtn.setAttribute("aria-expanded", "false");
    toggleBtn.textContent = t("citationShowMore");
    toggleBtn.addEventListener("click", () => {
      const isExpanded = toggleBtn.getAttribute("aria-expanded") === "true";
      const nextExpanded = !isExpanded;
      toggleBtn.setAttribute("aria-expanded", String(nextExpanded));
      snippetEl.textContent = nextExpanded ? fullText : collapsedText;
      toggleBtn.textContent = nextExpanded ? t("citationShowLess") : t("citationShowMore");
    });
    item.appendChild(toggleBtn);
  }

  return item;
}

function renderQueryResponse(data) {
  const grounded = Boolean(data && data.grounded);
  const citations = Array.isArray(data && data.citations) ? data.citations : [];

  elements.answerSection.classList.remove("is-hidden");

  elements.answerCard.classList.toggle("answer-card--abstained", !grounded);
  elements.answerText.textContent = stripMarkdownForDisplay((data && data.answer) || "");
  elements.copyAnswerLabel.textContent = t("copyAnswerBtn");

  if (!grounded) {
    elements.abstentionNote.textContent = t("abstentionNote");
    elements.abstentionNote.classList.remove("is-hidden");
  } else {
    elements.abstentionNote.textContent = "";
    elements.abstentionNote.classList.add("is-hidden");
  }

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
  elements.ingestFeedback.className = "feedback-box is-hidden";
  elements.ingestFeedback.replaceChildren();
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
    fetchIndexedDocuments();
  } catch {
    state.lastIngestError = t("networkError");
    renderIngestError(state.lastIngestError);
  } finally {
    state.isIngesting = false;
    updateButtonStates();
  }
}

async function handleDeleteSelectedDocument() {
  if (state.isDeletingDoc || state.isQuerying || !elements.docScopeSelect) {
    return;
  }
  const docId = elements.docScopeSelect.value.trim();
  if (!docId) {
    return;
  }

  const matched = state.documents.find((doc) => doc && doc.doc_id === docId);
  const filename = String((matched && matched.filename) || docId);
  const confirmMessage = t("deleteDocConfirm").replace("{filename}", filename);
  if (!window.confirm(confirmMessage)) {
    return;
  }

  state.isDeletingDoc = true;
  clearDocScopeFeedback();
  updateButtonStates();

  try {
    const response = await fetch(`/api/v1/documents/${encodeURIComponent(docId)}`, {
      method: "DELETE",
      headers: { Accept: "application/json" },
    });
    const payload = await parseJsonSafely(response);

    if (!response.ok) {
      state.lastDeleteError = extractSafeErrorMessage(payload, t("genericRequestError"));
      renderDocScopeFeedback();
      return;
    }

    elements.docScopeSelect.value = "";
    state.lastQueryResponse = null;
    elements.answerSection.classList.add("is-hidden");
    elements.answerText.textContent = "";
    elements.citationsList.replaceChildren();

    await fetchIndexedDocuments();
    elements.docScopeSelect.value = "";
    state.lastDeleteFilename = filename;
    renderDocScopeFeedback();
  } catch {
    state.lastDeleteError = t("networkError");
    renderDocScopeFeedback();
  } finally {
    state.isDeletingDoc = false;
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

  const selectedDocId = elements.docScopeSelect ? elements.docScopeSelect.value.trim() : "";
  const requestBody = {
    query: rawQuery,
    top_k: boundedTopK,
  };
  if (selectedDocId) {
    requestBody.doc_id = selectedDocId;
  }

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
      body: JSON.stringify(requestBody),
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
  elements.ingestBusy = document.getElementById("ingest-busy");
  elements.ingestFeedback = document.getElementById("ingest-feedback");

  elements.queryForm = document.getElementById("query-form");
  elements.docScopeSelect = document.getElementById("doc-scope-select");
  elements.deleteDocBtn = document.getElementById("delete-doc-btn");
  elements.deleteDocLabel = document.getElementById("delete-doc-label");
  elements.docScopeFeedback = document.getElementById("doc-scope-feedback");
  elements.queryInput = document.getElementById("query-input");
  elements.sampleChipButtons = Array.from(document.querySelectorAll("#sample-chips .chip-btn"));
  elements.topKSelect = document.getElementById("top-k-select");
  elements.clearQueryBtn = document.getElementById("clear-query-btn");
  elements.querySubmitBtn = document.getElementById("query-submit-btn");
  elements.queryBtnLabel = document.getElementById("query-btn-label");
  elements.queryBusy = document.getElementById("query-busy");
  elements.queryError = document.getElementById("query-error");

  elements.answerSection = document.getElementById("answer-section");
  elements.copyAnswerBtn = document.getElementById("copy-answer-btn");
  elements.copyAnswerLabel = document.getElementById("copy-answer-label");
  elements.answerCard = document.getElementById("answer-card");
  elements.answerText = document.getElementById("answer-text");
  elements.abstentionNote = document.getElementById("abstention-note");
  elements.citationsEmpty = document.getElementById("citations-empty");
  elements.citationsList = document.getElementById("citations-list");

  elements.langEnBtn.addEventListener("click", () => setLanguage("en"));
  elements.langArBtn.addEventListener("click", () => setLanguage("ar"));

  elements.fileInput.addEventListener("change", updateSelectedFileLabel);
  elements.ingestForm.addEventListener("submit", handleIngestSubmit);

  elements.sampleChipButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      if (state.isQuerying) {
        return;
      }
      elements.queryInput.value = btn.textContent || "";
      clearQueryError();
      elements.queryInput.focus();
    });
  });

  elements.clearQueryBtn.addEventListener("click", resetQuestionWorkspace);
  elements.copyAnswerBtn.addEventListener("click", handleCopyAnswer);
  elements.docScopeSelect.addEventListener("change", () => {
    clearDocScopeFeedback();
    updateDeleteButtonState();
  });
  elements.deleteDocBtn.addEventListener("click", handleDeleteSelectedDocument);

  elements.queryForm.addEventListener("submit", handleQuerySubmit);
  elements.queryInput.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      elements.queryForm.requestSubmit();
    }
  });

  setLanguage("en");
  fetchHealthStatus();
  fetchIndexedDocuments();
}

document.addEventListener("DOMContentLoaded", init);
