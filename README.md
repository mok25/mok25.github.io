# Personal Website

A minimalist, zero-dependency personal website with an editorial serif + sans aesthetic, light/dark mode toggle (`🌙` / `☀️`), LaTeX math (KaTeX), and deterministic running/reading trackers.

## Highlights

- **Typography & Palette:** Editorial serif headings paired with `17px` sans-serif prose, warm paper + pine light mode, and warm charcoal + sage dark mode (persisted in `localStorage` with zero theme flash).
- **Deterministic Yearly Trackers:** Hovering `running` shows `X miles in YYYY` and hovering `reading` shows `X books read in YYYY`, linking to `/running/` (seeded `[30, 50]` mi/week, static per week) and `/library/` (seeded `{1, 2, 3}` integer books/month, static per month) via `src/assets/stats.js`.
- **Markdown + KaTeX Sections:** `scratchpad` (`/scratchpad/`), `research & code` (`/research/`), `essays` (`/essays/`), `builds` (`/builds/`), `library` (`/library/`), and `linear maps` (`/playground/`).

## Quick Start

```bash
cd personal-website
npm run dev
```

Open `http://127.0.0.1:4321` in your browser. Run `npm run build` to build static output into `dist/`.
