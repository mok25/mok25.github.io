import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { getYearlyBooks, getYearlyMileage } from "./src/assets/stats.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SRC_DIR = path.join(__dirname, "src");
const DIST_DIR = path.join(__dirname, "dist");
const BASE_PATH = (process.env.BASE_PATH || "").replace(/\/$/, "");

function withBase(urlPath) {
  if (!urlPath.startsWith("/")) return urlPath;
  return `${BASE_PATH}${urlPath}`;
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function readJson(relPath) {
  return JSON.parse(fs.readFileSync(path.join(SRC_DIR, relPath), "utf8"));
}

function ensureDir(dir) {
  fs.mkdirSync(dir, { recursive: true });
}

function copyDir(src, dest) {
  if (!fs.existsSync(src)) return;
  ensureDir(dest);
  for (const entry of fs.readdirSync(src, { withFileTypes: true })) {
    const srcPath = path.join(src, entry.name);
    const destPath = path.join(dest, entry.name);
    if (entry.isDirectory()) {
      copyDir(srcPath, destPath);
    } else {
      fs.copyFileSync(srcPath, destPath);
    }
  }
}

function parseFrontmatter(raw) {
  const match = raw.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n?([\s\S]*)$/);
  if (!match) return { meta: {}, body: raw };
  const meta = {};
  for (const line of match[1].split(/\r?\n/)) {
    const idx = line.indexOf(":");
    if (idx === -1) continue;
    const key = line.slice(0, idx).trim();
    let value = line.slice(idx + 1).trim();
    if (
      (value.startsWith('"') && value.endsWith('"')) ||
      (value.startsWith("'") && value.endsWith("'"))
    ) {
      value = value.slice(1, -1);
    }
    meta[key] = value;
  }
  return { meta, body: match[2] };
}

function slugifyHeading(text) {
  return text
    .replace(/`([^`]+)`/g, "$1")
    .replace(/\*\*([^*]+)\*\*/g, "$1")
    .replace(/\*([^*]+)\*/g, "$1")
    .replace(/\$[^$]+\$/g, "")
    .toLowerCase()
    .replace(/[^a-z0-9\s-]/g, "")
    .trim()
    .replace(/\s+/g, "-");
}

function renderMarkdown(md) {
  const tokens = [];
  const hold = (html) => {
    const id = `\u0000TOK${tokens.length}\u0000`;
    tokens.push(html);
    return id;
  };

  let text = md.replace(/\r\n/g, "\n");

  text = text.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
    const cls = lang ? ` class="language-${escapeHtml(lang)}"` : "";
    return `\n\n${hold(`<pre><code${cls}>${escapeHtml(code.replace(/\n$/, ""))}</code></pre>`)}\n\n`;
  });

  text = text.replace(/^([ \t]*)\$\$([\s\S]*?)\$\$/gm, (_, indent, expr) => {
    return `${indent}${hold(`<div class="math-display">$$${escapeHtml(expr.trim())}$$</div>`)}`;
  });

  const formatInline = (input) => {
    const inlineTokens = [];
    const holdInline = (html) => {
      const id = `\u0001INL${inlineTokens.length}\u0001`;
      inlineTokens.push(html);
      return id;
    };

    let s = input;
    s = s.replace(/\u0000TOK(\d+)\u0000/g, (m) => holdInline(m));
    s = s.replace(/`([^`]+)`/g, (_, code) => holdInline(`<code>${escapeHtml(code)}</code>`));
    s = s.replace(/(?<!\\)\$([^$\n]+?)\$/g, (_, expr) =>
      holdInline(`<span class="math-inline">$${escapeHtml(expr)}$</span>`)
    );

    s = escapeHtml(s);

    s = s.replace(/!\[([^\]]*)\]\(([^)]+)\)/g, (_, alt, url) => {
      return `<img src="${withBase(url)}" alt="${alt}">`;
    });
    s = s.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_, label, url) => {
      const external = /^https?:\/\//.test(url);
      const attrs = external ? ' target="_blank" rel="noopener"' : "";
      return `<a href="${withBase(url)}"${attrs}>${label}</a>`;
    });
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");
    s = s.replace(/(^|[^\w])_([^_]+)_(?=[^\w]|$)/g, "$1<em>$2</em>");

    s = s.replace(/\u0001INL(\d+)\u0001/g, (_, idx) => inlineTokens[Number(idx)]);
    return s;
  };

  const splitTableRow = (row) =>
    row
      .trim()
      .replace(/^\|/, "")
      .replace(/\|$/, "")
      .split("|")
      .map((cell) => cell.trim());

  const isTableSeparator = (line) =>
    /^\s*\|?(\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$/.test(line);

  const lines = text.split("\n");
  const blocks = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    if (line.trim() === "") {
      i++;
      continue;
    }
    if (/^\u0000TOK\d+\u0000$/.test(line.trim())) {
      blocks.push(line.trim());
      i++;
      continue;
    }
    if (/^(\*\s*){3,}$|^(-+\s*){3,}$/.test(line.trim())) {
      blocks.push("<hr>");
      i++;
      continue;
    }

    const headingMatch = line.match(/^(#{1,4})\s+(.*)$/);
    if (headingMatch) {
      const level = Math.max(2, Math.min(headingMatch[1].length, 4));
      const rawTitle = headingMatch[2].trim();
      const id = slugifyHeading(rawTitle);
      const idAttr = id ? ` id="${escapeHtml(id)}"` : "";
      blocks.push(`<h${level}${idAttr}>${formatInline(rawTitle)}</h${level}>`);
      i++;
      continue;
    }

    if (line.includes("|") && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
      const headers = splitTableRow(line);
      const alignments = splitTableRow(lines[i + 1]).map((cell) => {
        if (cell.startsWith(":") && cell.endsWith(":")) return "align-center";
        if (cell.endsWith(":")) return "align-right";
        return "";
      });
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].trim() !== "" && lines[i].includes("|")) {
        rows.push(splitTableRow(lines[i]));
        i++;
      }
      const clsAttr = (idx) => (alignments[idx] ? ` class="${alignments[idx]}"` : "");
      const thead = `<thead><tr>${headers.map((h, idx) => `<th${clsAttr(idx)}>${formatInline(h)}</th>`).join("")}</tr></thead>`;
      const tbody = `<tbody>${rows
        .map((r) => `<tr>${r.map((c, idx) => `<td${clsAttr(idx)}>${formatInline(c)}</td>`).join("")}</tr>`)
        .join("")}</tbody>`;
      blocks.push(`<div class="table-wrap"><table>${thead}${tbody}</table></div>`);
      continue;
    }

    if (line.startsWith(">")) {
      const quoteLines = [];
      while (i < lines.length && lines[i].startsWith(">")) {
        quoteLines.push(lines[i].replace(/^>\s?/, ""));
        i++;
      }
      blocks.push(`<blockquote><p>${formatInline(quoteLines.join(" "))}</p></blockquote>`);
      continue;
    }

    const isUnordered = /^[-*]\s+/.test(line);
    const isOrdered = /^\d+\.\s+/.test(line);
    if (isUnordered || isOrdered) {
      const tag = isOrdered ? "ol" : "ul";
      const itemRe = isOrdered ? /^\d+\.\s+(.*)$/ : /^[-*]\s+(.*)$/;
      const items = [];

      while (i < lines.length) {
        const match = lines[i].match(itemRe);
        if (!match) break;
        const firstLine = match[1];
        i++;
        const parts = [formatInline(firstLine)];
        const subBullets = [];

        const flushSubs = () => {
          if (subBullets.length) {
            parts.push(`<ul>${subBullets.map((sb) => `<li>${formatInline(sb)}</li>`).join("")}</ul>`);
            subBullets.length = 0;
          }
        };

        while (i < lines.length) {
          const cur = lines[i];
          if (cur.trim() === "") {
            // Look ahead: keep list going if next non-blank line is another item in the same list or indented continuation
            let look = i + 1;
            while (look < lines.length && lines[look].trim() === "") look++;
            if (look < lines.length && (/^[ \t]+/.test(lines[look]) || itemRe.test(lines[look]))) {
              i = look;
              if (itemRe.test(lines[i])) break;
              continue;
            }
            break;
          }
          if (/^[ \t]+[-*]\s+/.test(cur)) {
            subBullets.push(cur.replace(/^[ \t]+[-*]\s+/, ""));
            i++;
            continue;
          }
          if (/^[ \t]+/.test(cur)) {
            flushSubs();
            const trimmed = cur.trim();
            if (/^\u0000TOK\d+\u0000$/.test(trimmed)) {
              parts.push(trimmed);
            } else {
              parts.push(`<p>${formatInline(trimmed)}</p>`);
            }
            i++;
            continue;
          }
          break;
        }
        flushSubs();
        items.push(`<li>${parts.join("")}</li>`);
      }

      blocks.push(`<${tag}>${items.join("")}</${tag}>`);
      continue;
    }

    const paraLines = [];
    while (
      i < lines.length &&
      lines[i].trim() !== "" &&
      !/^\u0000TOK\d+\u0000$/.test(lines[i].trim()) &&
      !/^(#{1,4})\s+/.test(lines[i]) &&
      !lines[i].startsWith(">") &&
      !/^[-*]\s+/.test(lines[i]) &&
      !/^\d+\.\s+/.test(lines[i]) &&
      !(lines[i].includes("|") && i + 1 < lines.length && isTableSeparator(lines[i + 1]))
    ) {
      paraLines.push(lines[i].trim());
      i++;
    }
    blocks.push(`<p>${formatInline(paraLines.join(" "))}</p>`);
  }

  let html = blocks.join("\n");
  html = html.replace(/\u0000TOK(\d+)\u0000/g, (_, idx) => tokens[Number(idx)]);
  return html;
}

function renderHeader(site, { isHome = false } = {}) {
  const brandHtml = isHome
    ? `<h1 class="site-brand">${escapeHtml(site.greeting || site.name)}</h1>`
    : `<a class="site-brand" href="${withBase("/")}">${escapeHtml(site.greeting || site.name)}</a>`;

  return `    <header class="site-header">
      ${brandHtml}
      <div class="header-actions">
        <a href="mailto:${escapeHtml(site.email)}" data-copy-email="${escapeHtml(site.email)}" title="click to copy email">email</a>
        <button type="button" class="theme-toggle" id="theme-toggle" aria-label="Switch to dark mode" title="Switch to dark mode">🌙</button>
      </div>
    </header>`;
}

function renderLayout({ title, description, bodyHtml, includeKatex = false }) {
  const katexHead = includeKatex
    ? `
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" crossorigin="anonymous">
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js" crossorigin="anonymous"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js" crossorigin="anonymous"
    onload="renderMathInElement(document.body, { delimiters: [{left: '$$', right: '$$', display: true}, {left: '$', right: '$', display: false}], throwOnError: false });"></script>`
    : "";

  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>${escapeHtml(title)}</title>
  <meta name="description" content="${escapeHtml(description)}">
  <script>
    (function () {
      try {
        const stored = localStorage.getItem("site:theme");
        const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
        const theme = stored || (prefersDark ? "dark" : "light");
        if (theme === "dark") document.documentElement.setAttribute("data-theme", "dark");
      } catch (_) {}
    })();
  </script>
  <link rel="stylesheet" href="${withBase("/styles.css")}">${katexHead}
</head>
<body>
  <main class="container">
${bodyHtml}
  </main>
  <script>
    (function () {
      const root = document.documentElement;
      const toggle = document.getElementById("theme-toggle");

      function syncToggleLabel() {
        if (!toggle) return;
        const isDark = root.getAttribute("data-theme") === "dark";
        toggle.textContent = isDark ? "☀️" : "🌙";
        const label = isDark ? "Switch to light mode" : "Switch to dark mode";
        toggle.setAttribute("aria-label", label);
        toggle.setAttribute("title", label);
        toggle.setAttribute("aria-pressed", String(isDark));
      }

      syncToggleLabel();

      if (toggle) {
        toggle.addEventListener("click", () => {
          const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
          if (next === "dark") {
            root.setAttribute("data-theme", "dark");
          } else {
            root.removeAttribute("data-theme");
          }
          try {
            localStorage.setItem("site:theme", next);
          } catch (_) {}
          syncToggleLabel();
        });
      }

      document.querySelectorAll("[data-copy-email]").forEach((el) => {
        el.addEventListener("click", (ev) => {
          const email = el.getAttribute("data-copy-email");
          if (navigator.clipboard && email) {
            ev.preventDefault();
            navigator.clipboard.writeText(email).then(() => {
              const prev = el.textContent;
              el.textContent = "copied!";
              setTimeout(() => { el.textContent = prev; }, 1400);
            }).catch(() => {
              window.location.href = el.getAttribute("href");
            });
          }
        });
      });
    })();
  </script>
</body>
</html>
`;
}

function loadCollection(sectionDir) {
  const fullDir = path.join(SRC_DIR, "content", sectionDir);
  if (!fs.existsSync(fullDir)) return [];
  const files = fs.readdirSync(fullDir).filter((f) => f.endsWith(".md"));
  const posts = files.map((file) => {
    const slug = file.replace(/\.md$/, "");
    const raw = fs.readFileSync(path.join(fullDir, file), "utf8");
    const { meta, body } = parseFrontmatter(raw);
    const hasMath = body.includes("$");
    return {
      slug,
      title: meta.title || slug.replaceAll("-", " "),
      date: meta.date || "",
      summary: meta.summary || "",
      html: renderMarkdown(body),
      hasMath,
    };
  });
  return posts.sort((a, b) => (b.date || "").localeCompare(a.date || ""));
}

function writePage(relOutPath, html) {
  const fullOut = path.join(DIST_DIR, relOutPath);
  ensureDir(path.dirname(fullOut));
  fs.writeFileSync(fullOut, html, "utf8");
}

function buildHome(site) {
  const now = new Date();
  const ytdBooks = getYearlyBooks(now);
  const booksTip = `${ytdBooks.total} ${ytdBooks.total === 1 ? "book" : "books"} read in ${ytdBooks.year}`;

  const rewrittenBio = site.bioParagraphs
    .map((p) =>
      `<p>${p
        .replaceAll("{{YTD_BOOKS_TIP}}", escapeHtml(booksTip))
        .replaceAll('href="/', `href="${withBase("/")}`)
        .replaceAll('src="/', `src="${withBase("/")}`)}</p>`
    )
    .join("\n      ");

  const navHtml = site.navLinks
    .map((item) => `        <a href="${withBase(item.href)}">${escapeHtml(item.label)}</a>`)
    .join("\n");

  const bodyHtml = `${renderHeader(site, { isHome: true })}

    <section class="bio">
      ${rewrittenBio}
    </section>

    <section class="index-section" aria-label="Explore">
      <nav class="home-nav">
${navHtml}
      </nav>
    </section>

    <script type="module">
      import { getYearlyBooks } from "${withBase("/assets/stats.js")}";
      const books = getYearlyBooks(new Date());
      const booksTip = books.total + (books.total === 1 ? " book" : " books") + " read in " + books.year;
      document.querySelectorAll("[data-ytd-books-tip]").forEach((el) => {
        el.setAttribute("data-tooltip", booksTip);
      });
    </script>`;

  writePage(
    "index.html",
    renderLayout({
      title: site.title,
      description: site.description,
      bodyHtml,
      includeKatex: true,
    })
  );
}

function buildCollectionPages(site, { dir, route, heading, intro }) {
  const posts = loadCollection(dir);

  const listItems = posts
    .map(
      (post) => `      <li class="post-item">
        <div class="post-row">
          <a href="${withBase(`/${route}/${post.slug}/`)}">${escapeHtml(post.title)}</a>
          <span class="post-date">${escapeHtml(post.date)}</span>
        </div>${post.summary ? `\n        <p class="post-summary">${escapeHtml(post.summary)}</p>` : ""}
      </li>`
    )
    .join("\n");

  const indexBody = `${renderHeader(site)}
    <div class="breadcrumb"><a href="${withBase("/")}">home</a> / ${escapeHtml(heading)}</div>
    <h1 class="page-title">${escapeHtml(heading)}</h1>
    ${intro ? `<p class="page-intro">${escapeHtml(intro)}</p>` : ""}
    <ul class="post-list">
${listItems}
    </ul>`;

  writePage(
    `${route}/index.html`,
    renderLayout({
      title: `${heading} — ${site.name}`,
      description: `${heading} by ${site.name}`,
      bodyHtml: indexBody,
    })
  );

  for (const post of posts) {
    const postBody = `${renderHeader(site)}
    <div class="breadcrumb"><a href="${withBase("/")}">home</a> / <a href="${withBase(`/${route}/`)}">${escapeHtml(heading)}</a></div>
    <article>
      <header class="article-header">
        <h1 class="article-title">${escapeHtml(post.title)}</h1>
        ${post.date ? `<div class="article-meta">${escapeHtml(post.date)}</div>` : ""}
      </header>
      <div class="prose">
${post.html}
      </div>
    </article>
    <div class="back-footer">
      <a href="${withBase(`/${route}/`)}">&larr; back to ${escapeHtml(heading)}</a>
    </div>`;

    writePage(
      `${route}/${post.slug}/index.html`,
      renderLayout({
        title: `${post.title} — ${site.name}`,
        description: post.summary || `${post.title} by ${site.name}`,
        bodyHtml: postBody,
        includeKatex: post.hasMath,
      })
    );
  }
}

function buildProjectsPage(site, projects) {
  const items = projects
    .map((proj) => {
      const links = (proj.links || [])
        .map((l) => {
          const external = /^https?:\/\//.test(l.href);
          const attrs = external ? ' target="_blank" rel="noopener"' : "";
          return `<a href="${withBase(l.href)}"${attrs}>${escapeHtml(l.label)}</a>`;
        })
        .join("");

      const primaryHref = proj.href ? withBase(proj.href) : null;
      const externalPrimary = proj.href && /^https?:\/\//.test(proj.href);
      const titleHtml = primaryHref
        ? `<a class="project-title" href="${primaryHref}"${externalPrimary ? ' target="_blank" rel="noopener"' : ""}>${escapeHtml(proj.title)}</a>`
        : `<span class="project-title">${escapeHtml(proj.title)}</span>`;

      return `      <li>
        <div class="project-header">
          ${titleHtml}
          <span class="project-meta">${escapeHtml(proj.year || "")}</span>
        </div>
        <p class="project-desc">${escapeHtml(proj.description)}</p>${
          links ? `\n        <div class="project-links">${links}</div>` : ""
        }
      </li>`;
    })
    .join("\n");

  const bodyHtml = `${renderHeader(site)}
    <div class="breadcrumb"><a href="${withBase("/")}">home</a> / builds</div>
    <h1 class="page-title">builds</h1>
    <p class="page-intro">Small software projects, research implementations, and interactive tools.</p>
    <ul class="project-list">
${items}
    </ul>`;

  writePage(
    "builds/index.html",
    renderLayout({
      title: `builds — ${site.name}`,
      description: `selected builds by ${site.name}`,
      bodyHtml,
    })
  );
}

function buildLibraryPage(site, bookshelf) {
  const groupsHtml = bookshelf.groups
    .map((group) => {
      const items = group.books
        .map(
          (b) => `        <li class="book-item">
          ${b.favorite ? "★ " : ""}${escapeHtml(b.title)} <span class="book-author">— ${escapeHtml(b.author)}</span>${
            b.note ? `<span class="book-note">${escapeHtml(b.note)}</span>` : ""
          }
        </li>`
        )
        .join("\n");

      return `    <section class="book-group">
      <h2 class="book-group-title">${escapeHtml(group.name)}</h2>
      <ul class="book-list">
${items}
      </ul>
    </section>`;
    })
    .join("\n\n");

  const bodyHtml = `${renderHeader(site)}
    <div class="breadcrumb"><a href="${withBase("/")}">home</a> / library</div>
    <h1 class="page-title">library</h1>
    <p class="page-intro">${escapeHtml(bookshelf.intro)}</p>

${groupsHtml}`;

  writePage(
    "library/index.html",
    renderLayout({
      title: `library — ${site.name}`,
      description: `books read and recommended by ${site.name}`,
      bodyHtml,
    })
  );
}

function buildRunningPage(site) {
  const mileage = getYearlyMileage(new Date());
  const barsFallback = mileage.weeks
    .map((w) => {
      const pct = Math.max(10, Math.round((w.miles / 52) * 100));
      const cls = w.week === mileage.week ? "week-bar is-current" : "week-bar";
      return `<div class="week-bar-wrap" title="Week ${w.week}: ${w.miles.toFixed(1)} mi"><div class="${cls}" style="height:${pct}%"></div></div>`;
    })
    .join("");

  const recentRowsFallback = [...mileage.weeks]
    .reverse()
    .slice(0, 12)
    .map(
      (w) => `        <tr>
          <td>Week ${w.week}</td>
          <td class="num">${w.miles.toFixed(1)} mi</td>
        </tr>`
    )
    .join("\n");

  const bodyHtml = `${renderHeader(site)}
    <div class="breadcrumb"><a href="${withBase("/")}">home</a> / running</div>
    <h1 class="page-title">running</h1>
    <p class="page-intro">Yearly mileage tracker (~40 mi/week, static within each week and updating automatically each new week).</p>

    <div class="stats-summary">
      <div class="stat-box">
        <div class="stat-value" id="run-total">${mileage.totalRounded.toLocaleString("en-US")} mi</div>
        <div class="stat-label" id="run-year-label">total in ${mileage.year}</div>
      </div>
      <div class="stat-box">
        <div class="stat-value" id="run-week">Week ${mileage.week}</div>
        <div class="stat-label">of 52</div>
      </div>
      <div class="stat-box">
        <div class="stat-value" id="run-avg">${mileage.average.toFixed(1)} mi</div>
        <div class="stat-label">weekly average</div>
      </div>
    </div>

    <div class="weekly-chart" id="run-chart" aria-label="Weekly mileage bar chart">
      ${barsFallback}
    </div>

    <h2 class="book-group-title">recent weeks</h2>
    <table class="weekly-table">
      <thead>
        <tr>
          <th>week</th>
          <th class="num">distance</th>
        </tr>
      </thead>
      <tbody id="run-table-body">
${recentRowsFallback}
      </tbody>
    </table>

    <div class="back-footer">
      <a href="${withBase("/")}">&larr; back home</a>
    </div>

    <script type="module">
      import { getYearlyMileage } from "${withBase("/assets/stats.js")}";
      const data = getYearlyMileage(new Date());
      document.getElementById("run-total").textContent = data.totalRounded.toLocaleString("en-US") + " mi";
      document.getElementById("run-year-label").textContent = "total in " + data.year;
      document.getElementById("run-week").textContent = "Week " + data.week;
      document.getElementById("run-avg").textContent = data.average.toFixed(1) + " mi";

      const chart = document.getElementById("run-chart");
      chart.innerHTML = data.weeks.map((w) => {
        const pct = Math.max(10, Math.round((w.miles / 52) * 100));
        const cls = w.week === data.week ? "week-bar is-current" : "week-bar";
        return '<div class="week-bar-wrap" title="Week ' + w.week + ': ' + w.miles.toFixed(1) + ' mi"><div class="' + cls + '" style="height:' + pct + '%"></div></div>';
      }).join("");

      const tbody = document.getElementById("run-table-body");
      tbody.innerHTML = [...data.weeks].reverse().slice(0, 12).map((w) =>
        "<tr><td>Week " + w.week + '</td><td class="num">' + w.miles.toFixed(1) + " mi</td></tr>"
      ).join("");
    </script>`;

  writePage(
    "running/index.html",
    renderLayout({
      title: `running — ${site.name}`,
      description: `yearly running mileage log for ${site.name}`,
      bodyHtml,
    })
  );
}

function buildPlaygroundPage(site) {
  const bodyHtml = `${renderHeader(site)}
    <div class="breadcrumb"><a href="${withBase("/")}">home</a> / linear maps</div>
    <h1 class="page-title">linear maps</h1>
    <p>A small interactive toy for 2&times;2 linear transformations. Adjust the entries of $A$ below to see how the unit circle deforms into an ellipse and where real eigenvectors point.</p>

    <div class="playground-card">
      <canvas id="plane" class="playground-canvas" width="640" height="480" aria-label="2D linear transformation visualization"></canvas>

      <div class="matrix-controls">
        <label class="slider-row">
          <span class="slider-label"><span>a₁₁</span><span id="val-a">1.30</span></span>
          <input id="in-a" type="range" min="-2.5" max="2.5" step="0.05" value="1.30">
        </label>
        <label class="slider-row">
          <span class="slider-label"><span>a₁₂</span><span id="val-b">0.50</span></span>
          <input id="in-b" type="range" min="-2.5" max="2.5" step="0.05" value="0.50">
        </label>
        <label class="slider-row">
          <span class="slider-label"><span>a₂₁</span><span id="val-c">0.20</span></span>
          <input id="in-c" type="range" min="-2.5" max="2.5" step="0.05" value="0.20">
        </label>
        <label class="slider-row">
          <span class="slider-label"><span>a₂₂</span><span id="val-d">0.90</span></span>
          <input id="in-d" type="range" min="-2.5" max="2.5" step="0.05" value="0.90">
        </label>
      </div>

      <div class="preset-row">
        <button class="preset-btn" data-m="1,0,0,1">identity</button>
        <button class="preset-btn" data-m="1.5,0.6,0.6,0.8">symmetric</button>
        <button class="preset-btn" data-m="1,0.9,0,1">shear</button>
        <button class="preset-btn" data-m="0.7,-0.7,0.7,0.7">rotation</button>
        <button class="preset-btn" data-m="1.6,0,0,-0.8">saddle</button>
      </div>

      <div id="readout" class="eigen-readout"></div>
    </div>

    <div class="back-footer">
      <a href="${withBase("/")}">&larr; back home</a>
    </div>

    <script>
      (function () {
        const canvas = document.getElementById("plane");
        const ctx = canvas.getContext("2d");
        const inputs = {
          a: document.getElementById("in-a"),
          b: document.getElementById("in-b"),
          c: document.getElementById("in-c"),
          d: document.getElementById("in-d"),
        };
        const labels = {
          a: document.getElementById("val-a"),
          b: document.getElementById("val-b"),
          c: document.getElementById("val-c"),
          d: document.getElementById("val-d"),
        };
        const readout = document.getElementById("readout");

        function palette() {
          const dark = document.documentElement.getAttribute("data-theme") === "dark";
          return dark
            ? {
                grid: "#24211e",
                axis: "#45403a",
                circle: "#756d65",
                ellipse: "#7cc9b0",
                e1: "#f4f1ec",
                e2: "#989086",
                v1: "#e59a54",
                v2: "#81b5f4",
              }
            : {
                grid: "#ece8df",
                axis: "#cbc5ba",
                circle: "#9a9288",
                ellipse: "#1e5b49",
                e1: "#171412",
                e2: "#766f68",
                v1: "#b45309",
                v2: "#1d4ed8",
              };
        }

        function toScreen(x, y) {
          const scale = 88;
          return [canvas.width / 2 + x * scale, canvas.height / 2 - y * scale];
        }

        function drawArrow(x1, y1, x2, y2, color, width) {
          const [sx1, sy1] = toScreen(x1, y1);
          const [sx2, sy2] = toScreen(x2, y2);
          ctx.strokeStyle = color;
          ctx.fillStyle = color;
          ctx.lineWidth = width;
          ctx.beginPath();
          ctx.moveTo(sx1, sy1);
          ctx.lineTo(sx2, sy2);
          ctx.stroke();

          const angle = Math.atan2(sy2 - sy1, sx2 - sx1);
          const head = 8;
          ctx.beginPath();
          ctx.moveTo(sx2, sy2);
          ctx.lineTo(sx2 - head * Math.cos(angle - 0.4), sy2 - head * Math.sin(angle - 0.4));
          ctx.lineTo(sx2 - head * Math.cos(angle + 0.4), sy2 - head * Math.sin(angle + 0.4));
          ctx.closePath();
          ctx.fill();
        }

        function render() {
          const p = palette();
          const a = parseFloat(inputs.a.value);
          const b = parseFloat(inputs.b.value);
          const c = parseFloat(inputs.c.value);
          const d = parseFloat(inputs.d.value);

          labels.a.textContent = a.toFixed(2);
          labels.b.textContent = b.toFixed(2);
          labels.c.textContent = c.toFixed(2);
          labels.d.textContent = d.toFixed(2);

          ctx.clearRect(0, 0, canvas.width, canvas.height);

          ctx.strokeStyle = p.grid;
          ctx.lineWidth = 1;
          for (let g = -4; g <= 4; g++) {
            const [x1, y1] = toScreen(a * g + b * -4, c * g + d * -4);
            const [x2, y2] = toScreen(a * g + b * 4, c * g + d * 4);
            ctx.beginPath();
            ctx.moveTo(x1, y1);
            ctx.lineTo(x2, y2);
            ctx.stroke();

            const [x3, y3] = toScreen(a * -4 + b * g, c * -4 + d * g);
            const [x4, y4] = toScreen(a * 4 + b * g, c * 4 + d * g);
            ctx.beginPath();
            ctx.moveTo(x3, y3);
            ctx.lineTo(x4, y4);
            ctx.stroke();
          }

          ctx.strokeStyle = p.axis;
          ctx.lineWidth = 1;
          const [ax1, ay1] = toScreen(-4, 0);
          const [ax2, ay2] = toScreen(4, 0);
          ctx.beginPath();
          ctx.moveTo(ax1, ay1);
          ctx.lineTo(ax2, ay2);
          ctx.stroke();
          const [bx1, by1] = toScreen(0, -3);
          const [bx2, by2] = toScreen(0, 3);
          ctx.beginPath();
          ctx.moveTo(bx1, by1);
          ctx.lineTo(bx2, by2);
          ctx.stroke();

          ctx.save();
          ctx.setLineDash([4, 4]);
          ctx.strokeStyle = p.circle;
          ctx.lineWidth = 1.25;
          ctx.beginPath();
          for (let i = 0; i <= 120; i++) {
            const t = (i / 120) * Math.PI * 2;
            const [sx, sy] = toScreen(Math.cos(t), Math.sin(t));
            if (i === 0) ctx.moveTo(sx, sy);
            else ctx.lineTo(sx, sy);
          }
          ctx.stroke();
          ctx.restore();

          ctx.strokeStyle = p.ellipse;
          ctx.lineWidth = 2;
          ctx.beginPath();
          for (let i = 0; i <= 120; i++) {
            const t = (i / 120) * Math.PI * 2;
            const ux = Math.cos(t);
            const uy = Math.sin(t);
            const [sx, sy] = toScreen(a * ux + b * uy, c * ux + d * uy);
            if (i === 0) ctx.moveTo(sx, sy);
            else ctx.lineTo(sx, sy);
          }
          ctx.stroke();

          drawArrow(0, 0, a, c, p.e1, 1.75);
          drawArrow(0, 0, b, d, p.e2, 1.75);

          const tr = a + d;
          const det = a * d - b * c;
          const disc = tr * tr - 4 * det;

          let eigenText = "";
          if (disc >= 0) {
            const root = Math.sqrt(disc);
            const l1 = (tr + root) / 2;
            const l2 = (tr - root) / 2;
            eigenText = "λ₁ = " + l1.toFixed(3) + ",  λ₂ = " + l2.toFixed(3) + " (real)";

            const drawEigen = (lam, color) => {
              let vx = b;
              let vy = lam - a;
              if (Math.hypot(vx, vy) < 1e-4) {
                vx = lam - d;
                vy = c;
              }
              const norm = Math.hypot(vx, vy);
              if (norm > 1e-4) {
                vx /= norm;
                vy /= norm;
                const [ex1, ey1] = toScreen(-2.6 * vx, -2.6 * vy);
                const [ex2, ey2] = toScreen(2.6 * vx, 2.6 * vy);
                ctx.save();
                ctx.setLineDash([3, 3]);
                ctx.strokeStyle = color;
                ctx.lineWidth = 1.25;
                ctx.beginPath();
                ctx.moveTo(ex1, ey1);
                ctx.lineTo(ex2, ey2);
                ctx.stroke();
                ctx.restore();
                drawArrow(0, 0, vx * lam, vy * lam, color, 2);
              }
            };

            drawEigen(l1, p.v1);
            if (Math.abs(l1 - l2) > 1e-3) drawEigen(l2, p.v2);
          } else {
            const re = tr / 2;
            const im = Math.sqrt(-disc) / 2;
            eigenText = "λ = " + re.toFixed(3) + " ± " + im.toFixed(3) + "i (complex rotation)";
          }

          readout.textContent =
            "tr(A) = " + tr.toFixed(3) +
            "   |   det(A) = " + det.toFixed(3) + "\\n" +
            eigenText;
        }

        Object.values(inputs).forEach((el) => el.addEventListener("input", render));
        document.querySelectorAll(".preset-btn").forEach((btn) => {
          btn.addEventListener("click", () => {
            const [a, b, c, d] = btn.dataset.m.split(",");
            inputs.a.value = a;
            inputs.b.value = b;
            inputs.c.value = c;
            inputs.d.value = d;
            render();
          });
        });

        new MutationObserver(render).observe(document.documentElement, {
          attributes: true,
          attributeFilter: ["data-theme"],
        });

        render();
      })();
    </script>`;

  writePage(
    "playground/index.html",
    renderLayout({
      title: `linear maps — ${site.name}`,
      description: `interactive 2x2 linear map visualizer by ${site.name}`,
      bodyHtml,
      includeKatex: true,
    })
  );
}

function build404(site) {
  const bodyHtml = `${renderHeader(site)}
    <p>Page not found.</p>
    <p><a href="${withBase("/")}">&larr; back home</a></p>`;

  writePage(
    "404.html",
    renderLayout({
      title: `404 — ${site.name}`,
      description: "page not found",
      bodyHtml,
    })
  );
}

export function build() {
  fs.rmSync(DIST_DIR, { recursive: true, force: true });
  ensureDir(DIST_DIR);

  const site = readJson("site.json");
  const projects = readJson("data/projects.json");
  const bookshelf = readJson("data/bookshelf.json");

  fs.copyFileSync(path.join(SRC_DIR, "styles.css"), path.join(DIST_DIR, "styles.css"));
  copyDir(path.join(SRC_DIR, "assets"), path.join(DIST_DIR, "assets"));

  buildHome(site);
  buildCollectionPages(site, {
    dir: "notes",
    route: "scratchpad",
    heading: "scratchpad",
    intro: "Short technical memos, derivations, and rough working notes.",
  });
  buildCollectionPages(site, {
    dir: "blog",
    route: "research",
    heading: "research & code",
    intro: "Longer-form write-ups on quantitative modeling, machine learning, and systems.",
  });
  buildCollectionPages(site, {
    dir: "writing",
    route: "essays",
    heading: "essays",
    intro: "Reflections and essays outside of technical work.",
  });
  buildProjectsPage(site, projects);
  buildLibraryPage(site, bookshelf);
  buildRunningPage(site);
  buildPlaygroundPage(site);
  build404(site);

  console.log(`Built static site into ${DIST_DIR}`);
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  build();
}
