import { SentimentLSTM } from "./lstm.js";

const I18N = {
  en: {
    kicker: "NLP · LSTM · PyTorch",
    title: "Sentiment Reading Tape",
    lede: "An LSTM trained from scratch on 8,530 movie-review sentences reads your text one word at a time. Watch where it changes its mind.",
    inputLabel: "Review sentence (English)",
    loading: "Loading the model…",
    ready: (n) => `Model ready · ${n.toLocaleString("en")} words in vocabulary · runs locally in your browser`,
    loadError: "The model file could not be loaded. Refresh the page or open it from a web server.",
    empty: "Type an English sentence to see the analysis.",
    noLatin: "This model reads English only. Try an English sentence.",
    verdict: "Final verdict",
    neg: "negative",
    pos: "positive",
    probLabel: "P(positive)",
    tapeTitle: "The reading tape",
    tapeHint: "Each word is underlined with the model's opinion after reading it. The small number is how much that word moved the verdict. Dashed words were never seen in training.",
    chartCaption: "P(positive) after each word. Above the dashed line the model leans positive.",
    cardTitle: "Model card",
    cardNote: "Measured on the held-out Rotten Tomatoes test split. A TF-IDF + logistic-regression baseline beats this small LSTM on accuracy; the LSTM is here because it can show its reasoning word by word.",
    limit1: "English only, trained on short film-review sentences.",
    limit2: "Sarcasm and long contrastive sentences remain hard.",
    limit3: "Everything runs in your browser; no text leaves this page.",
    by: "Built by",
    role: "Data Analytics | Business Intelligence | Artificial Intelligence",
    source: "Source code",
    portfolio: "Portfolio",
    stats: { lstm_accuracy: "LSTM accuracy", lstm_f1: "LSTM F1", lstm_auc: "LSTM ROC-AUC", tfidf_accuracy: "TF-IDF baseline", test_n: "Test sentences" },
    langButton: "العربية",
    labels: { positive: "positive", negative: "negative" },
  },
  ar: {
    kicker: "معالجة اللغة · LSTM · PyTorch",
    title: "شريط قراءة المشاعر",
    lede: "نموذج LSTM مدرَّب من الصفر على 8,530 جملة من مراجعات الأفلام، يقرأ نصك كلمة كلمة. تابع اللحظة التي يغيّر فيها رأيه.",
    inputLabel: "جملة المراجعة (بالإنجليزية)",
    loading: "جارٍ تحميل النموذج…",
    ready: (n) => `النموذج جاهز · ${n.toLocaleString("ar")} كلمة في المفردات · يعمل محليًا في متصفحك`,
    loadError: "تعذّر تحميل ملف النموذج. حدّث الصفحة أو افتحها عبر خادم ويب.",
    empty: "اكتب جملة بالإنجليزية لعرض التحليل.",
    noLatin: "النموذج يقرأ الإنجليزية فقط. جرّب جملة بالإنجليزية.",
    verdict: "الحكم النهائي",
    neg: "سلبي",
    pos: "إيجابي",
    probLabel: "احتمال الإيجابية",
    tapeTitle: "شريط القراءة",
    tapeHint: "تحت كل كلمة خط بلون رأي النموذج بعد قراءتها، والرقم الصغير مقدار ما حرّكته الكلمة في الحكم. الكلمات ذات الخط المتقطع لم يرها النموذج أثناء التدريب.",
    chartCaption: "احتمال الإيجابية بعد كل كلمة. فوق الخط المتقطع يميل النموذج إلى الإيجابية.",
    cardTitle: "بطاقة النموذج",
    cardNote: "النتائج مقاسة على جزء الاختبار المعزول من بيانات Rotten Tomatoes. نموذج TF-IDF مع الانحدار اللوجستي يتفوق على نموذج LSTM الصغير في الدقة، واخترنا نموذج LSTM للعرض لأنه يكشف طريقة تفكيره كلمة بكلمة.",
    limit1: "يدعم الإنجليزية فقط، ومدرّب على جمل قصيرة من مراجعات الأفلام.",
    limit2: "السخرية والجمل الطويلة المتناقضة ما زالت صعبة عليه.",
    limit3: "كل شيء يعمل داخل متصفحك، ولا يُرسل أي نص خارج الصفحة.",
    by: "إعداد",
    role: "تحليل البيانات | ذكاء الأعمال | الذكاء الاصطناعي",
    source: "الكود المصدري",
    portfolio: "معرض الأعمال",
    stats: { lstm_accuracy: "دقة LSTM", lstm_f1: "مقياس F1 لنموذج LSTM", lstm_auc: "ROC-AUC لنموذج LSTM", tfidf_accuracy: "نموذج TF-IDF المرجعي", test_n: "جمل الاختبار" },
    langButton: "English",
    labels: { positive: "إيجابي", negative: "سلبي" },
  },
};

const EXAMPLES = [
  "The plot is thin and the first hour drags, but the performances are wonderful.",
  "A beautifully acted film that never finds its rhythm.",
  "Funny, smart and surprisingly moving.",
  "This isn't a good movie, it's a dull one.",
  "I wanted to love it, but it was boring.",
];

const $ = (id) => document.getElementById(id);
let lang = new URLSearchParams(location.search).get("lang") === "ar" ? "ar" : "en";
let model = null;
let lastState = "loading";

function t(key) { return I18N[lang][key]; }

function applyLanguage() {
  const root = document.documentElement;
  root.lang = lang;
  root.dir = lang === "ar" ? "rtl" : "ltr";
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const v = t(el.dataset.i18n);
    if (typeof v === "string") el.textContent = v;
  });
  $("lang").textContent = t("langButton");
  $("lang").setAttribute("aria-label", lang === "ar" ? "Switch to English" : "التبديل إلى العربية");
  renderStatus();
  renderCard();
  analyse();
}

function renderStatus() {
  const s = $("status");
  s.classList.toggle("error", lastState === "error");
  if (lastState === "loading") s.textContent = t("loading");
  else if (lastState === "error") s.textContent = t("loadError");
  else if (lastState === "empty") s.textContent = t("empty");
  else if (lastState === "noLatin") s.textContent = t("noLatin");
  else if (model) s.textContent = t("ready")(model.vocab.size);
}

const color = (p) => {
  // Interpolate negative -> neutral -> positive.
  const lerp = (a, b, k) => Math.round(a + (b - a) * k);
  const [n, m, q] = [[200, 85, 61], [222, 212, 196], [31, 111, 139]];
  const [a, b, k] = p < 0.5 ? [n, m, p / 0.5] : [m, q, (p - 0.5) / 0.5];
  return `rgb(${lerp(a[0], b[0], k)}, ${lerp(a[1], b[1], k)}, ${lerp(a[2], b[2], k)})`;
};

function renderChart(steps) {
  const svg = $("chart");
  const W = 720, H = 220, L = 44, R = 40, T = 14, B = 34;
  const x = (i) => L + (steps.length === 1 ? (W - L - R) / 2 : (i * (W - L - R)) / (steps.length - 1));
  const y = (p) => T + (1 - p) * (H - T - B);
  const pts = steps.map((s, i) => `${x(i).toFixed(1)},${y(s.p).toFixed(1)}`).join(" ");
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((v) =>
    `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="${v === 0.5 ? "#1f1a17" : "#eee6d8"}" ${v === 0.5 ? 'stroke-dasharray="4 4"' : ""}/>` +
    `<text x="${L - 8}" y="${y(v) + 4}" text-anchor="end" font-size="11" fill="#5b524a" font-family="monospace">${v.toFixed(2)}</text>`).join("");
  const labels = steps.map((s, i) => steps.length <= 24 || i % Math.ceil(steps.length / 24) === 0
    ? `<text x="${x(i)}" y="${H - 12}" text-anchor="middle" font-size="11" fill="#5b524a">${escapeHtml(s.token)}</text>` : "").join("");
  const dots = steps.map((s, i) => `<circle cx="${x(i)}" cy="${y(s.p)}" r="4.5" fill="${color(s.p)}" stroke="#1f1a17" stroke-width="1"><title>${escapeHtml(s.token)}: ${s.p.toFixed(3)}</title></circle>`).join("");
  svg.innerHTML = `<title id="chart-title">${t("chartCaption")}</title>${ticks}<polyline points="${pts}" fill="none" stroke="#1f1a17" stroke-width="2"/>${dots}${labels}`;
}

function escapeHtml(s) {
  return s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
}

function analyse() {
  if (!model) return;
  const text = $("text").value;
  const steps = model.analyse(text);
  const show = steps.length > 0;
  $("verdict").hidden = $("tape-section").hidden = !show;
  if (!show) {
    lastState = /[A-Za-z]/.test(text) || !text.trim() ? "empty" : "noLatin";
    renderStatus();
    return;
  }
  lastState = "ready";
  renderStatus();
  const p = steps[steps.length - 1].p;
  const label = p >= 0.5 ? "positive" : "negative";
  const v = $("verdict-text");
  v.textContent = I18N[lang].labels[label];
  v.className = p >= 0.5 ? "is-pos" : "is-neg";
  $("prob").textContent = p.toFixed(3);
  $("meter-pin").style.left = `${(p * 100).toFixed(1)}%`;

  const tape = $("tape");
  tape.innerHTML = "";
  steps.forEach((s, i) => {
    const prev = i === 0 ? 0.5 : steps[i - 1].p;
    const d = s.p - prev;
    const li = document.createElement("li");
    li.style.setProperty("--c", color(s.p));
    if (!s.known) li.classList.add("unk");
    li.title = `P(positive) = ${s.p.toFixed(3)}`;
    li.innerHTML = `<span>${escapeHtml(s.token)}</span><small class="${d > 0.005 ? "up" : d < -0.005 ? "down" : ""}">${d >= 0 ? "+" : "−"}${Math.abs(d).toFixed(2)}</small>`;
    tape.appendChild(li);
  });
  renderChart(steps);
}

function renderCard() {
  if (!model || !model.metrics) return;
  const m = model.metrics;
  const fmt = (k, v) => (k === "test_n" ? v.toLocaleString(lang) : k === "lstm_auc" || k === "lstm_f1" ? v.toFixed(3) : `${(v * 100).toFixed(1)}%`);
  $("stats").innerHTML = Object.entries(t("stats"))
    .map(([k, label]) => `<div><dt>${label}</dt><dd>${fmt(k, m[k])}</dd></div>`).join("");
  $("card").hidden = false;
}

function renderExamples() {
  const box = $("examples");
  EXAMPLES.forEach((e) => {
    const b = document.createElement("button");
    b.type = "button";
    b.setAttribute("role", "listitem");
    b.textContent = e.length > 42 ? `${e.slice(0, 40)}…` : e;
    b.title = e;
    b.addEventListener("click", () => { $("text").value = e; analyse(); });
    box.appendChild(b);
  });
}

let timer;
$("text").addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(analyse, 120); });
$("lang").addEventListener("click", () => {
  lang = lang === "en" ? "ar" : "en";
  const url = new URL(location.href);
  if (lang === "ar") url.searchParams.set("lang", "ar"); else url.searchParams.delete("lang");
  history.replaceState(null, "", url);
  applyLanguage();
});

renderExamples();
applyLanguage();
fetch("model.json")
  .then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); })
  .then((payload) => { model = new SentimentLSTM(payload); lastState = "ready"; applyLanguage(); })
  .catch(() => { lastState = "error"; renderStatus(); });
