---
title: building a fast static site with zero dependencies
date: 2026-09-12
summary: why a 200-line script and plain CSS often beat a full frontend framework for a personal homepage.
---

Personal websites tend to outlive the JavaScript frameworks they are built with. If you revisit a site two years later just to add a paragraph or fix a typo, the last thing you want is a broken dependency tree.

A surprisingly small setup covers everything a technical personal site needs:

- Plain HTML templates and a single CSS file with CSS custom properties.
- Markdown files with lightweight frontmatter compiled to static folders (`dist/blog/<slug>/index.html`).
- KaTeX loaded only on pages that actually contain equations.

The whole build finishes in well under 50 milliseconds, has zero `node_modules`, and deploys directly to GitHub Pages, Cloudflare Pages, or Vercel.
