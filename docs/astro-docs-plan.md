# Astro Starlight Docs Plan (`numenomics.com/docs`)

> [!NOTE]
> **Historical Blueprint:** The Astro Starlight documentation site and interactive WebAssembly `.num` playground described here are now live at [numenomics.com](https://numenomics.com) (maintained in [`Numenomics/site`](https://github.com/Numenomics/site)).

Concrete blueprint for hosting Numenomics PPL (`.num`) documentation on **Astro Starlight**, integrating cleanly with the existing Cloudflare Workers static-assets repository at `site/` (`wrangler.toml`).

---

## 1. Repository & Deployment Integration

Current `site/` serves plain static files from `site/public/` via Cloudflare Workers Assets:

```toml
# site/wrangler.toml
name = "numenomics-site"
compatibility_date = "2026-12-01"
routes = [
  { pattern = "numenomics.com", custom_domain = true }
]

[assets]
directory = "./public"
not_found_handling = "404-page"
```

### Target Layout

Add a sibling `site/docs/` Astro Starlight workspace (keeping the zero-build landing page in `site/public/` untouched) and emit its production build directly into `site/public/docs/`:

```text
site/
├── public/
│   ├── index.html          # existing landing page (unchanged)
│   ├── 404.html            # existing 404 page
│   ├── llms.txt            # copied/generated root agent index
│   ├── llms-full.txt       # concatenated raw Markdown corpus for agents
│   └── docs/               # Astro Starlight build output (base: '/docs')
├── docs/
│   ├── package.json
│   ├── astro.config.mjs
│   ├── scripts/
│   │   └── generate-llms.mjs
│   └── src/
│       ├── content/docs/
│       │   ├── index.mdx
│       │   ├── quickstart.mdx
│       │   ├── rosetta-stone.mdx
│       │   ├── language/
│       │   │   ├── syntax.md
│       │   │   ├── dims-and-plates.md
│       │   │   ├── supports-and-stages.md
│       │   │   └── modules-and-submodels.md
│       │   ├── compiler/
│       │   │   ├── passes.md
│       │   │   ├── certificates.md
│       │   │   └── diagnostics.md
│       │   └── tooling/
│       │       ├── cli.md
│       │       ├── lsp.md
│       │       └── mcp.md
│       └── components/
│           └── NumPlayground.astro
└── wrangler.toml           # unchanged: continues serving ./public
```

In `site/.github/workflows/deploy.yml`, run `npm ci && npm run build` inside `site/docs/` before `wrangler deploy`. Configure `astro.config.mjs` with:

- `site: 'https://numenomics.com'`
- `base: '/docs'`
- `outDir: '../public/docs'`
- `trailingSlash: 'always'`
- Custom Shiki TextMate grammar for `.num` highlighting (`module`, `import`, `model`, `plate`, `observe`, `emit`, `scan`, `scan_all`, `seq`, `set`, `nested`, `select`, `potential`, supports, distributions).
- Self-hosted Alegreya and Alegreya Sans fonts copied from `site/public/assets/fonts/` to match the main brand site.

---

## 2. Agent-Native Outputs (Build-Time Generation)

Every `npm run build` in `site/docs/` runs `scripts/generate-llms.mjs` after Astro builds:

1. **`/llms.txt` (`site/public/llms.txt`)**
   - Seeded from `numenomics/docs/llms.txt` with resolved canonical `https://numenomics.com/docs/...` URLs.
   - Lists every doc page with a one-line summary and a direct link to its raw `.md` mirror.
2. **`/llms-full.txt` (`site/public/llms-full.txt`)**
   - Single concatenated Markdown document containing the complete grammar spec, Rosetta Stone, Pass 0–6 docs, and diagnostic code reference (`N00`–`N30`) for single-fetch ingestion by LLMs and coding agents.
3. **Raw `.md` mirrors per route (`site/public/docs/<route>.md`)**
   - For every page under `src/content/docs/**/*.{md,mdx}`, strip frontmatter/JSX imports, convert `<TabItem label="...">` blocks into clean Markdown headings (`#### .num`, `#### R`, `#### Python`, `#### Stan`, `#### PyMC`), and write the plain Markdown alongside the HTML route (e.g., `/docs/rosetta-stone/` → `/docs/rosetta-stone.md`).
   - Optionally expose a Cloudflare `_headers` entry serving `*.md` and `llms*.txt` with `Content-Type: text/markdown; charset=utf-8` (or `text/plain; charset=utf-8`) and `Cache-Control: public, max-age=3600`.

### Content Parity CI Check

Run a workspace sync step (in `numenomics` CI or release script) that verifies every `.num` code fence extracted from `numenomics/docs/rosetta-stone.md` (Sections 1–12) parses, lowers, and passes `numenomics check`—preventing docs drift from the compiler.

---

## 3. Side-by-Side Surface Tabs (`<Tabs>`)

Use Starlight's built-in `@astrojs/starlight/components` `<Tabs syncKey="surface">` and `<TabItem>` so readers switching to **`.num`**, **R**, **Python**, **Stan**, or **PyMC** keep their selected tab synced across the entire site:

```mdx
import { Tabs, TabItem } from '@astrojs/starlight/components';

<Tabs syncKey="surface">
  <TabItem label=".num">
    ```num
    model schools[School, Obs](
        school: index[School][Obs],
        y: real[Obs]
    ) {
        mu ~ normal(0, 5)
        tau: positive ~ half_normal(5)
        sigma: positive ~ exponential(1)
        plate g in School {
            alpha[g] ~ normal(mu, tau)
        }
        plate i in Obs {
            observe y[i] ~ normal(alpha[school[i]], sigma)
        }
    }
    ```
  </TabItem>
  <TabItem label="R">...</TabItem>
  <TabItem label="Python">...</TabItem>
  <TabItem label="Stan">...</TabItem>
  <TabItem label="PyMC">...</TabItem>
</Tabs>
```

---

## 4. Interactive Browser Playground (`bindings/numenomics-wasm`)

`numenomics/bindings/numenomics-wasm` already targets `wasm32-unknown-unknown` with `wasm-bindgen` over Layers 0–2a (`numenomics-core`, `numenomics-diag`, `numenomics-algo`). To power an interactive `.num` playground inside `NumPlayground.astro`:

1. **Extend `numenomics-wasm` (thin leaf exports, zero math in JS):**
   - `check_num(source: &str) -> String`: parses, lowers, Pass-0 validates, returns JSON diagnostics (including `N30` counterexamples).
   - `format_num(source: &str) -> Result<String, JsValue>`: runs `numenomics_syntax::format_source`.
   - `explain_num(source: &str, data_json: &str) -> Result<String, JsValue>`: compiles `CompiledPlan` and returns `plan.explain(&dim_sizes)` + JSON pass/elimination summary (`alpha` → Pass 4 `LogQuad`/`BlockDiag`).
   - Optional: add `numenomics-syntax`, `numenomics-model`, `numenomics-passes` as dependencies (all already `wasm32-unknown-unknown`-compatible per workspace `Cargo.toml`).
2. **Build artifact & bundle:**
   - Run `wasm-pack build bindings/numenomics-wasm --target web --out-dir ../../site/docs/public/wasm` during CI (or publish prebuilt pkg artifact).
3. **Frontend component (`NumPlayground.astro`):**
   - Lightweight editor (CodeMirror 6 or plain textarea fallback with progressive enhancement) preloaded with `schools.num` and `hmm.num` presets.
   - Live client-side buttons: **Check**, **Format**, **Explain**, **Sample (WASM)** — zero backend server required, fully static on Cloudflare Workers Assets.
   - Displays inline Pass 4 elimination badge (`10,003 → 3 sampling dims`) and clickable `N30` counterexample cards.
4. **No-JS & accessibility fallback:**
   - Renders the static `.num` source block and precomputed `numenomics explain` output verbatim so the page stays readable without WebAssembly or JavaScript.
