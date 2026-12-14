// vwedjat site: the shared header, footer and user-guide menu (edit DOCS below to add a
// page), copy buttons on code blocks, an article's table of contents, and
// the math and code rendering of the libraries a page loads.
//
// A page sets <body data-root="../"> (the path to the site root) and, for the user guide,
// data-doc="server" (its id in DOCS); it holds <header data-site-header>,
// <footer data-site-footer> and, in the guide, <aside data-docs-nav>.

const DOCS = [
  { section: "Getting started", pages: [
    { id: "intro", title: "Introduction", path: "docs/" },
    { id: "installation", title: "Installation", path: "docs/installation/" },
    { id: "quickstart", title: "Quick start", path: "docs/quickstart/" },
  ] },
  { section: "Using vwedjat", pages: [
    { id: "cli", title: "Command line", path: "docs/cli/" },
    { id: "server", title: "OpenAI-compatible server", path: "docs/server/" },
    { id: "models", title: "Models", path: "docs/models/" },
  ] },
  { section: "Performance", pages: [
    { id: "benchmarking", title: "Benchmarking", path: "docs/benchmarking/" },
    { id: "monitoring", title: "Metrics and tracing", path: "docs/monitoring/" },
  ] },
  { section: "Internals", pages: [
    { id: "architecture", title: "Architecture", path: "docs/architecture/" },
  ] },
];

const GITHUB = "https://github.com/dotieuthien/vwedjat";

// The posts, newest first: the blog menu on each post. Add a post here and as a card on blog/.
const POSTS = [
  { title: "Offline Zipformer ASR: from one request at a time to 768 users on one RTX 3060",
    path: "blog/zipformer-asr-offline/", date: "Dec 14, 2026" },
];

// English first; Vietnamese for the shared parts and the home page. An element with
// data-i18n="key" gets the string; data-i18n-html="key" for strings with markup. The user
// guide and the blog are in English; in Vietnamese they say so at the top.
const STRINGS = {
  en: {
    "nav.guide": "User guide", "nav.blog": "Blog", "nav.models": "Models",
    "foot.tagline": "Lightweight, fast speech inference on ggml.", "foot.docs": "Docs", "foot.project": "Project",
    "foot.quickstart": "Quick start", "foot.api": "Server API", "foot.models": "Models",
    "foot.issues": "Issues", "foot.license": 'Code under the <a href="' + GITHUB + '/blob/main/LICENSE">MIT License</a>.',
    "foot.made": "Open source, built in Vietnam.",
    "pager.prev": "Previous", "pager.next": "Next", "toc": "On this page",
    "note.english": "",
    "hero.title": "Lightweight, fast speech inference on ggml",
    "hero.lead": "One C++ binary that runs speech models and serves them with high throughput, from an app on your own machine to a service for many users.",
    "hero.start": "Get started", "hero.guide": "User guide",
    "hero.caption": "Serve a model, then call it",
    "welcome": "<strong>vwedjat</strong> is an inference engine for speech models built on <a href=\"https://github.com/ggml-org/ggml\">ggml</a>. It aims to be light enough for a laptop and fast enough to serve your users: no Python at runtime, every stage of a model batched, and the OpenAI audio API.",
    "read.title": "From the blog", "meta.blog": "Blog", "meta.guide": "User guide",
    "card.quickstart.title": "Quick start: from a binary to transcripts in three commands",
    "card.quickstart.text": "Transcribe a file, start the server, and call it from curl or any OpenAI client.",
    "card.arch.title": "How a request flows: coordinator, stages, batch policies",
    "card.arch.text": "Each model is a pipeline of stages, each with its own scheduler, so batches form per stage.",
    "quote.text": "A DFT is a matrix product. On Ampere GPUs a matrix product rounds its inputs to ten bits, and the quiet bands of a spectrum do not survive that. So we split every operand in three.",
    "quote.by": "From “Offline Zipformer ASR”, Step 5", "quote.cta": "Read the post",
    "why.kicker": "Why vwedjat", "why.title": "Light, fast, high throughput",
    "why.1.title": "Light", "why.1.text": "One C++ binary. No Python.",
    "why.2.title": "Fast", "why.2.text": "ggml graphs on CPU, CUDA and Metal.",
    "why.3.title": "High throughput", "why.3.text": "Many streams batched on one GPU.",
    "blog.kicker": "From the blog", "blog.title": "Latest", "blog.all": "All posts →",
    "post.zipformer.title": "Offline Zipformer ASR: from one request at a time to 768 users on one RTX 3060",
    "post.zipformer.text": "Batching that keeps every answer, profiling instead of guessing, direct convolutions, two stages, and a filterbank and a greedy search on the GPU.",
    "post.zipformer.meta": "Dec 14, 2026 · 15 min read",
    "stat.1": "users talking at once, on one RTX 3060",
    "stat.2": "to transcribe a 10 s utterance",
    "stat.3": "real time at full load",
    "stat.note": "Offline Zipformer, LibriSpeech test-clean, WER 2.00%. <a href=\"blog/zipformer-asr-offline/\">How we measured it</a>",
    "who.title": "For your app, or for your users",
    "who.1.title": "Personal",
    "who.1.text": "Runs on your laptop. Your audio stays on your machine.",
    "who.2.title": "Business",
    "who.2.text": "Serve your users through an OpenAI-compatible API.",
    "hero.eyebrow": "Inference engine on ggml",
    "hero.title2": "Light. Fast. <em>Built to serve.</em>",
    "welcome2": "<strong>vwedjat</strong> is an inference engine for speech models, built on ggml. Light enough for a laptop, fast enough to serve your users.",
    "blogpage.title": "Notes from building vwedjat",
    "blogpage.lead": "How the engine is built and measured, with the code and the commands behind it.",
  },
  vi: {
    "nav.guide": "Hướng dẫn", "nav.blog": "Blog", "nav.models": "Mô hình",
    "foot.tagline": "Suy luận tiếng nói nhẹ và nhanh trên ggml.", "foot.docs": "Tài liệu", "foot.project": "Dự án",
    "foot.quickstart": "Bắt đầu nhanh", "foot.api": "API của server", "foot.models": "Mô hình",
    "foot.issues": "Báo lỗi", "foot.license": 'Mã nguồn theo <a href="' + GITHUB + '/blob/main/LICENSE">giấy phép MIT</a>.',
    "foot.made": "Mã nguồn mở, làm tại Việt Nam.",
    "pager.prev": "Trang trước", "pager.next": "Trang sau", "toc": "Trong trang này",
    "note.english": "Trang này hiện chỉ có bằng tiếng Anh.",
    "hero.title": "Suy luận tiếng nói nhẹ và nhanh trên ggml",
    "hero.lead": "Một binary C++ chạy các mô hình tiếng nói và phục vụ chúng với throughput cao, từ một ứng dụng trên máy của bạn tới một dịch vụ cho nhiều người dùng.",
    "hero.start": "Bắt đầu", "hero.guide": "Hướng dẫn",
    "hero.caption": "Chạy một model, rồi gọi nó",
    "welcome": "<strong>vwedjat</strong> là một inference engine cho mô hình tiếng nói, xây trên <a href=\"https://github.com/ggml-org/ggml\">ggml</a>. Mục tiêu là đủ nhẹ để chạy trên laptop và đủ nhanh để phục vụ người dùng của bạn: không cần Python khi chạy, mọi stage của mô hình đều gom batch, và nói chuẩn API audio của OpenAI.",
    "read.title": "Từ blog", "meta.blog": "Blog", "meta.guide": "Hướng dẫn",
    "card.quickstart.title": "Bắt đầu nhanh: từ binary tới bản chép lời trong ba lệnh",
    "card.quickstart.text": "Chép lời một file, chạy server, rồi gọi nó bằng curl hoặc bất kỳ client OpenAI nào.",
    "card.arch.title": "Một request đi qua đâu: coordinator, stage, batch policy",
    "card.arch.text": "Mỗi model là một pipeline nhiều stage, mỗi stage có scheduler riêng, nên batch được gom theo từng stage.",
    "quote.text": "DFT là một phép nhân ma trận. Trên GPU Ampere, phép nhân ma trận làm tròn đầu vào còn mười bit, và những dải yên lặng của phổ không sống sót qua đó. Nên chúng tôi tách mỗi toán hạng làm ba.",
    "quote.by": "Trích “Offline Zipformer ASR”, bước 5", "quote.cta": "Đọc bài viết",
    "why.kicker": "Vì sao chọn vwedjat", "why.title": "Nhẹ, nhanh, throughput cao",
    "why.1.title": "Nhẹ", "why.1.text": "Một binary C++. Không cần Python.",
    "why.2.title": "Nhanh", "why.2.text": "Graph ggml trên CPU, CUDA và Metal.",
    "why.3.title": "Throughput cao", "why.3.text": "Nhiều luồng gom batch trên một GPU.",
    "blog.kicker": "Từ blog", "blog.title": "Mới nhất", "blog.all": "Tất cả bài viết →",
    "post.zipformer.title": "Zipformer ASR offline: từ từng request một tới 768 người dùng trên một RTX 3060",
    "post.zipformer.text": "Batch mà vẫn giữ đúng từng kết quả, profile thay vì đoán, conv trực tiếp, hai stage, fbank và greedy search trên GPU.",
    "post.zipformer.meta": "14/12/2026 · 15 phút đọc",
    "stat.1": "người nói cùng lúc, trên một RTX 3060",
    "stat.2": "để chép lời một câu 10 giây",
    "stat.3": "nhanh hơn thời gian thực khi tải đầy",
    "stat.note": "Zipformer offline, LibriSpeech test-clean, WER 2,00%. <a href=\"blog/zipformer-asr-offline/\">Cách chúng tôi đo</a>",
    "who.title": "Cho ứng dụng của bạn, hoặc cho người dùng của bạn",
    "who.1.title": "Cá nhân",
    "who.1.text": "Chạy trên laptop. Âm thanh không rời khỏi máy.",
    "who.2.title": "Doanh nghiệp",
    "who.2.text": "Phục vụ người dùng qua API tương thích OpenAI.",
    "hero.eyebrow": "Inference engine trên ggml",
    "hero.title2": "Nhẹ. Nhanh. <em>Sẵn sàng phục vụ.</em>",
    "welcome2": "<strong>vwedjat</strong> là inference engine cho mô hình tiếng nói, xây trên ggml. Đủ nhẹ cho laptop, đủ nhanh để phục vụ người dùng của bạn.",
    "blogpage.title": "Ghi chép khi xây vwedjat",
    "blogpage.lead": "Engine được xây và đo như thế nào, kèm code và các lệnh đằng sau.",
  },
};

let LANG = "en";
try {
  const saved = localStorage.getItem("lang");
  if (saved === "en" || saved === "vi") LANG = saved;
} catch (e) { /* storage unavailable: English */ }
document.documentElement.lang = LANG;

function t(key) {
  return (STRINGS[LANG] && STRINGS[LANG][key] !== undefined ? STRINGS[LANG][key] : STRINGS.en[key]) || "";
}

(function () {
  const root = document.documentElement;


  const GITHUB_ICON = '<svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8 0c4.42 0 8 3.58 8 8a8.013 8.013 0 0 1-5.45 7.59c-.4.08-.55-.17-.55-.38 0-.27.01-1.13.01-2.2 0-.75-.25-1.23-.54-1.48 1.78-.2 3.65-.88 3.65-3.95 0-.88-.31-1.59-.82-2.15.08-.2.36-1.02-.08-2.12 0 0-.67-.22-2.2.82-.64-.18-1.32-.27-2-.27-.68 0-1.36.09-2 .27-1.53-1.03-2.2-.82-2.2-.82-.44 1.1-.16 1.92-.08 2.12-.51.56-.82 1.28-.82 2.15 0 3.06 1.86 3.75 3.64 3.95-.23.2-.44.55-.51 1.07-.46.21-1.61.55-2.33-.66-.15-.24-.6-.83-1.23-.82-.67.01-.27.38.01.53.34.19.73.9.82 1.13.16.45.68 1.31 2.69.94 0 .67.01 1.3.01 1.49 0 .21-.15.45-.55.38A7.995 7.995 0 0 1 0 8c0-4.42 3.58-8 8-8Z"/></svg>';

  function header(r, active) {
    const link = (href, text, key, cls) =>
      `<a class="${cls || ""}${active === key ? " active" : ""}" href="${href}">${text}</a>`;
    return `<div class="wrap">
      <a class="brand" href="${r}">
        <img src="${r}images/logo-dark.svg" alt="">
        <span><span class="v">v</span>wedjat</span>
      </a>
      <nav class="nav-links">
        ${link(r + "docs/", t("nav.guide"), "docs")}
        ${link(r + "blog/", t("nav.blog"), "blog")}
        <a class="icon-btn" href="${GITHUB}" aria-label="GitHub">${GITHUB_ICON}</a>
        <button class="icon-btn" type="button" data-lang-toggle aria-label="English / Tiếng Việt">${LANG === "en" ? "VI" : "EN"}</button>
      </nav>
    </div>`;
  }

  function footer(r) {
    return `<div class="wrap">
      <div class="cols">
        <div><h4>vwedjat</h4><p style="margin:0;color:#9b978f;">${t("foot.tagline")}</p></div>
        <div><h4>${t("foot.docs")}</h4><ul>
          <li><a href="${r}docs/quickstart/">${t("foot.quickstart")}</a></li>
          <li><a href="${r}docs/server/">${t("foot.api")}</a></li>
          <li><a href="${r}docs/models/">${t("foot.models")}</a></li>
        </ul></div>
        <div><h4>${t("foot.project")}</h4><ul>
          <li><a href="${GITHUB}">GitHub</a></li>
          <li><a href="${r}blog/">Blog</a></li>
          <li><a href="${GITHUB}/issues">${t("foot.issues")}</a></li>
        </ul></div>
      </div>
      <div class="legal">
        <span>${t("foot.license")}</span>
        <span>${t("foot.made")}</span>
      </div>
    </div>`;
  }

  function docsNav(r, current) {
    let html = "";
    let prev = null, next = null, seen = false;
    for (const s of DOCS) {
      html += `<div class="docs-section">${s.section}</div>`;
      for (const p of s.pages) {
        const on = p.id === current;
        if (on) seen = true; else if (!seen) prev = p; else if (!next) next = p;
        html += `<a class="${on ? "active" : ""}" href="${r}${p.path}">${p.title}</a>`;
      }
    }
    return { html, prev, next };
  }

  document.addEventListener("DOMContentLoaded", function () {
    const body = document.body;
    const r = body.dataset.root || "";
    const section = body.dataset.doc ? "docs" : body.dataset.section || "";

    const h = document.querySelector("[data-site-header]");
    if (h) { h.classList.add("nav"); h.innerHTML = header(r, section); }
    const f = document.querySelector("[data-site-footer]");
    if (f) { f.classList.add("footer"); f.innerHTML = footer(r); }

    const blogNav = document.querySelector("[data-blog-nav]");
    if (blogNav) {
      const here = location.pathname;
      blogNav.innerHTML = `<div class="docs-section">${t("nav.blog")}</div>` +
        `<a href="${r}blog/">${t("blog.all")}</a>` +
        POSTS.map(function (p) {
          const on = here.endsWith(p.path);
          return `<a class="${on ? "active" : ""}" href="${r}${p.path}">${p.title}<span class="post-date">${p.date}</span></a>`;
        }).join("");
    }

    const nav = document.querySelector("[data-docs-nav]");
    if (nav) {
      const { html, prev, next } = docsNav(r, body.dataset.doc);
      nav.innerHTML = html;
      const pager = document.querySelector("[data-docs-pager]");
      if (pager) {
        pager.innerHTML =
          (prev ? `<a href="${r}${prev.path}"><span>${t("pager.prev")}</span>${prev.title}</a>` : "<span></span>") +
          (next ? `<a class="next" href="${r}${next.path}"><span>${t("pager.next")}</span>${next.title}</a>` : "");
      }
    }

    document.querySelectorAll("[data-i18n]").forEach(function (el) { el.textContent = t(el.dataset.i18n); });
    document.querySelectorAll("[data-i18n-html]").forEach(function (el) { el.innerHTML = t(el.dataset.i18nHtml); });
    document.querySelectorAll(".toc-title").forEach(function (el) { el.textContent = t("toc"); });
    const prose = document.querySelector(".prose");
    if (prose && LANG !== "en" && t("note.english")) {
      const note = document.createElement("p");
      note.className = "lang-note";
      note.textContent = t("note.english");
      prose.prepend(note);
    }
    const lang = document.querySelector("[data-lang-toggle]");
    if (lang) {
      lang.addEventListener("click", function () {
        try { localStorage.setItem("lang", LANG === "en" ? "vi" : "en"); } catch (e) { /* not kept */ }
        location.reload();
      });
    }


    // code: highlight, then a copy button on each block
    if (window.hljs) window.hljs.highlightAll();
    document.querySelectorAll("pre > code").forEach(function (code) {
      const button = document.createElement("button");
      button.className = "copy-btn";
      button.type = "button";
      button.textContent = "Copy";
      button.addEventListener("click", function () {
        navigator.clipboard.writeText(code.innerText).then(function () {
          button.textContent = "Copied";
          setTimeout(function () { button.textContent = "Copy"; }, 1500);
        });
      });
      code.parentElement.appendChild(button);
    });

    // math: $...$ inline, $$...$$ display
    if (window.renderMathInElement) {
      window.renderMathInElement(document.body, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "$", right: "$", display: false },
        ],
        ignoredTags: ["script", "noscript", "style", "textarea", "pre", "code"],
        throwOnError: false,
      });
    }

    // table of contents: the h2 of the page
    const toc = document.querySelector("[data-toc]");
    const headings = document.querySelectorAll(".prose h2");
    if (toc && headings.length) {
      const links = [];
      headings.forEach(function (hd) {
        if (!hd.id) hd.id = hd.textContent.toLowerCase().trim().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
        const a = document.createElement("a");
        a.href = "#" + hd.id;
        a.textContent = hd.textContent;
        toc.appendChild(a);
        links.push(a);
      });
      const observer = new IntersectionObserver(function (entries) {
        entries.forEach(function (entry) {
          if (!entry.isIntersecting) return;
          links.forEach(function (a) { a.classList.toggle("active", a.hash === "#" + entry.target.id); });
        });
      }, { rootMargin: "0px 0px -70% 0px" });
      headings.forEach(function (hd) { observer.observe(hd); });
    }
  });
})();
