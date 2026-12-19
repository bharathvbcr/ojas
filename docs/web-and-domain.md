# ojas Web Documentation, Visual Identity & Domain Architecture

Survey & Deployment Date: 2026-10-01.

---

## 1. Web Portal & Interactive Application

The interactive web documentation for **ojas** is hosted at:
* **Primary Custom Domain:** [`https://ojas.vbcr.dev/`](https://ojas.vbcr.dev/)
* **Portfolio Integrated Route:** [`https://bharath.vbcr.dev/ojas`](https://bharath.vbcr.dev/ojas)
* **GitHub Repository:** [`https://github.com/bharathvbcr/ojas`](https://github.com/bharathvbcr/ojas)

The application source lives at [`site/index.html`](../site/index.html) and is the only copy. Preview it locally by serving `site/` (for example `python3 -m http.server -d site`); `docs/` carries no generated copy.

```mermaid
flowchart TD
    User["Developer / Researcher"] --> DNS["DNS Query: ojas.vbcr.dev"]
    DNS --> Edge["Firebase Hosting Edge (199.36.158.100)"]
    Edge --> HostingSite["Dedicated ojas Firebase Hosting Site (target: ojas)"]
    HostingSite --> Site["site/index.html & site/reference/ (Static Files, no SPA rewrite)"]
    
    subgraph Portal["ojas Interactive Application Subsystems"]
        Determinism["Determinism lab: split-k vs Numerics::Exact float32 sum"]
        BudgetLab["Budget lab: Budget::try_reserve and Budget::child"]
        DeviceLab["Device lab: LoadModel with no silent CPU fallback"]
        PanicLab["Panic lab: gusset ErrPanic, ErrPoisoned, Close"]
        CheckedLab["Checked lab: shape overflow and narrow windows"]
        Arena["Benchmarks: ojas vs PyTorch CPU, both runs"]
        Sandbox["Code samples (Go / Rust / C exports)"]
        RunsToday["What runs today: model, trainer, Go API, devices"]
        Crates["Workspace crate catalog"]
    end
    
    Site --> Portal
```

---

## 2. Visual Identity (One Logo)

### Concept
In Sanskrit systems philosophy, **ojas** is the essence that vitalizes strength — the reserve spent during intense endeavor. Here it is the energy a training step spends.

There is one logo: a regular icosahedron of smoked dark liquid glass, with oxblood ink swirling round a glowing core, lit by a thin crimson rim. It shares its material with the LiquiTask logo (a glass cube of the same dark red liquid), so the two read as one family.

The wordmark is always live text ("ojas", Plus Jakarta Sans 800 on the card, Fira Code in the site header), never part of the logo.

Palette, sampled from the render: core `#f85b56`, crimson `#c21719`, oxblood `#560d12`, smoke `#1b0002`.

### Source

[`docs/brand/ojas-logo-source.png`](brand/ojas-logo-source.png) is the only source: a 1024×1024 render from the local Qwen-Image-2.1 studio (MLSystemsLab), `POST /api/generate` with `width`/`height` 1024, 40 steps, seed 101, and this prompt:

> Premium app icon logo on a pure black background. A single small regular icosahedron made of smoked dark liquid glass floats in the exact centre, occupying only the central sixty percent of the square frame with wide empty black margin on every side. Inside the glass, deep oxblood and crimson liquid swirls like red ink in water, and at its heart a small glowing ember-red core of light shines out through the facets. Crisp glossy facet edges with thin bright crimson rim light. Minimal, iconic, symmetrical, studio 3D product render, sharp focus.

The same seed at another size gives a different image, so a larger master means a new render, not a re-run.

### Assets

The model's "transparent" option only adds words to the prompt; its output is opaque. [`docs/brand/render.sh`](brand/render.sh) therefore cuts the logo out of its black background (alpha from brightness, colour un-premultiplied), then rasterizes [`docs/brand/render.html`](brand/render.html) in headless Chrome for the tile, plate and card. Glass on a light background turns clear and loses its colour, so anywhere the background may be light the logo sits in its dark tile.

| Asset | Path | Use |
| :--- | :--- | :--- |
| Logo, transparent | `site/assets/ojas-logo.png`, `ojas-logo.webp` (704×704) | Cut-out used to rasterize the tile, plate, and card |
| Tile 512 | `site/assets/ojas-tile-512.png` | README, site header and footer, JSON-LD `image`, any light background |
| Favicon 32 | `site/assets/favicon-32.png` | Browser tab (tile) |
| Apple touch icon 180 | `site/assets/apple-touch-icon.png` | iOS home screen (opaque plate) |
| Manifest icons 192 / 512 | `site/assets/icon-192.png`, `site/assets/icon-512.png` | `site.webmanifest`, maskable (logo inside the safe zone) |
| Social card 1200×630 | `site/assets/ojas-og.png` | `og:image`, `twitter:image` |

### Regenerating the Assets

From the repository root, online (the social card loads Google Fonts), with Google Chrome and ImageMagick installed:

```bash
sh docs/brand/render.sh
```

> [!NOTE]
> The script's last step runs `scripts/sitegen`, which regenerates `site/reference/` and the test counts. `docs/` holds no copy of `site/`. Re-run `sitegen` after any edit to `site/index.html`, since its test counts are marked spans filled from `docs/data/test-runs.json`.
---

## 3. Domain Wiring & Firebase Hosting Architecture (`vbcr.dev`)

`ojas.vbcr.dev` already resolves to Firebase Hosting (`199.36.158.100`). Rather than migrating DNS to GitHub Pages, `ojas` deploys `./site` directly to a **dedicated Firebase Hosting site** inside the existing `bharath-vbcr` Firebase project, keeping all `vbcr.dev` properties on one provider without affecting `bharath.vbcr.dev` (`bharath-vbcr.web.app`).

### Static Hosting Configuration
1. **Firebase Hosting config ([`firebase.json`](../firebase.json)):**
   * Serves `"public": "site"` on Hosting target `"ojas"` with `"cleanUrls": false`.
   * **No catch-all SPA rewrite** (`rewrites` is omitted), so missing paths and assets return real HTTP 404 responses instead of serving `index.html`.
   * Applies strict security headers (`Strict-Transport-Security`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, `Permissions-Policy`) on `**` and static caching headers on `/assets/**`.
   * Ignores legacy `site/CNAME` (the deploy workflow no longer depends on `site/CNAME`).
2. **Project & target mapping ([`.firebaserc`](../.firebaserc)):**
   * Maps the default project `bharath-vbcr` and hosting target `ojas` to site ID `ojas-vbcr-dev` (overridable in CI via `FIREBASE_PROJECT_ID` and `FIREBASE_HOSTING_SITE`).
3. **Canonical origin & crawlers:**
   * [`site/robots.txt`](../site/robots.txt) and `siteURL` in [`scripts/sitegen/main.go`](../scripts/sitegen/main.go) point to `https://ojas.vbcr.dev`.
4. **Automated CI/CD Deployment ([`.github/workflows/deploy-pages.yml`](../.github/workflows/deploy-pages.yml)):**
   * On pull requests and pushes to `main`, the `check` job runs `sitegen` (`go vet`, `go test`, `-check`), `benchreport` (`go vet`, `go test`, `plots -check`), Firebase JSON validation, and `./scripts/check_live_docs_test.sh` without requiring live Firebase credentials.
   * On pushes to `main` (and `workflow_dispatch`), the `deploy` job authenticates to Google Cloud via Workload Identity Federation (`id-token: write`), deploys `./site` to `hosting:ojas`, and runs [`scripts/check_live_docs.sh`](../scripts/check_live_docs.sh) against `https://ojas.vbcr.dev` to verify HTTP 200 on `/`, `/reference/index.html`, `/reference/handbook-getting-started.html`, `/assets/ojas.js`, canonical URL `https://ojas.vbcr.dev/`, and HTTP 404 on missing assets.
   * Same-repo pull requests can optionally deploy ephemeral 7-day preview channels when `FIREBASE_PREVIEW_ENABLED` is set to `true`.
5. **Integrated Portfolio Router (`Portfolio` / `vbcr.dev`):**
   * `https://bharath.vbcr.dev/ojas` continues to work on the portfolio site (`bharath-vbcr.web.app`) independently of the dedicated `ojas.vbcr.dev` Hosting site.
   * All canonical references, OpenGraph tags, and Twitter cards in `site/index.html` resolve to `https://ojas.vbcr.dev/`.

### Owner Runbook: Firebase Hosting & WIF Setup (Manual Steps)

Automated PRs only modify repository files and never touch live Firebase sites, IAM bindings, or DNS records. Complete the following one-time setup before merging and triggering the first deploy:

1. **Create a second Hosting site in the existing Firebase project (`bharath-vbcr`):**
   * Open **Firebase Console -> Hosting -> Add another site** (or run `firebase hosting:sites:create ojas-vbcr-dev --project bharath-vbcr`).
   * Multiple Hosting sites are supported on the existing Firebase project without upgrading billing tiers or adding paid services.
   * If you pick a site ID other than `ojas-vbcr-dev`, update `.firebaserc` or set the `FIREBASE_HOSTING_SITE` repository variable.
2. **Move `ojas.vbcr.dev` from `bharath-vbcr.web.app` to the new `ojas` site:**
   * In **Firebase Console -> Hosting**, select the portfolio site (`bharath-vbcr.web.app`), locate custom domain `ojas.vbcr.dev`, and remove it from the portfolio site (leave `bharath.vbcr.dev` untouched).
   * Select the new `ojas` Hosting site (`ojas-vbcr-dev`), click **Add custom domain**, and bind `ojas.vbcr.dev`.
   * Because DNS already points to Firebase Hosting (`199.36.158.100`), no DNS provider migration is required; confirm TLS certificate status becomes **Connected**.
3. **Configure Google Cloud Workload Identity Federation (WIF) & least-privilege IAM:**
   * Create (or reuse) a Workload Identity Pool and GitHub OIDC Provider (`https://token.actions.githubusercontent.com`) in project `bharath-vbcr` with an attribute condition restricting tokens to this repository and branch/environment:
     ```text
     assertion.repository == 'bharathvbcr/ojas' && (assertion.ref == 'refs/heads/main' || assertion.environment == 'firebase-hosting')
     ```
     *(If enabling optional same-repo PR previews via `FIREBASE_PREVIEW_ENABLED=true`, also allow `assertion.environment == 'firebase-preview'`.)*
   * Create a dedicated deploy service account, e.g. `ojas-docs-deployer@bharath-vbcr.iam.gserviceaccount.com`.
   * Bind `roles/iam.workloadIdentityUser` on that service account to the `bharathvbcr/ojas` WIF principal.
   * Grant least-privilege Firebase Hosting deployment permissions to `ojas-docs-deployer@bharath-vbcr.iam.gserviceaccount.com` scoped with an IAM condition to **only** the `ojas` Hosting site resource (`projects/bharath-vbcr/sites/ojas-vbcr-dev`), using a custom role with only `firebasehosting.sites.get`, `firebasehosting.sites.update`, `firebasehosting.versions.*`, `firebasehosting.releases.*`, and `firebasehosting.channels.*` (or `roles/firebasehosting.admin` conditioned on that site). Do **not** grant access to `bharath-vbcr.web.app`.
4. **Configure GitHub Repository Variables & Environment Protection:**
   * In **GitHub -> Settings -> Secrets and variables -> Actions -> Variables**, set:
     * `FIREBASE_PROJECT_ID` = `bharath-vbcr`
     * `FIREBASE_HOSTING_SITE` = `ojas-vbcr-dev` *(optional if matching `.firebaserc`)*
     * `GCP_WORKLOAD_IDENTITY_PROVIDER` = `projects/<PROJECT_NUMBER>/locations/global/workloadIdentityPools/<POOL>/providers/<PROVIDER>`
     * `GCP_SERVICE_ACCOUNT` = `ojas-docs-deployer@bharath-vbcr.iam.gserviceaccount.com`
     * `FIREBASE_PREVIEW_ENABLED` = `true` *(optional; omit to disable PR preview channels)*
   * In **GitHub -> Settings -> Environments**, create the `firebase-hosting` environment (restricted to `main` branch deployments, with optional required reviewers).
5. **Verify live deployment:**
   * After merging to `main` (or running `workflow_dispatch`), confirm `.github/workflows/deploy-pages.yml` succeeds and run:
     ```bash
     ./scripts/check_live_docs.sh https://ojas.vbcr.dev
     ```

### Security Impact & IAM Scope
* **No long-lived credentials:** GitHub Actions authenticates to Google Cloud using short-lived OIDC tokens (`id-token: write`) via Workload Identity Federation. No service account JSON keys are created or stored in GitHub Secrets.
* **Branch & fork isolation:** The production `deploy` job only runs on `push` to `main` or `workflow_dispatch` inside the `firebase-hosting` environment. The optional `preview` job is gated to same-repo pull requests (`github.event.pull_request.head.repo.full_name == github.repository`) and opt-in `FIREBASE_PREVIEW_ENABLED == 'true'`, enforced by [`scripts/check_workflow_gates.sh`](../scripts/check_workflow_gates.sh). Untrusted fork pull requests never receive OIDC tokens.
* **Blast-radius containment:** Least-privilege IAM scoped to the dedicated `ojas` Hosting site ensures `bharathvbcr/ojas` CI can only publish static files to `ojas.vbcr.dev` and cannot modify `bharath.vbcr.dev` (`bharath-vbcr.web.app`), Cloud Functions, Firestore, or billing settings.

---

## 4. Interactive Features

The site is one page, `site/index.html`. The labs, why, benchmarks, roadmap, and guide are sections of that page. Each interactive piece demonstrates one ojas guarantee. Results it prints use the error text from the source, and benchmark numbers come from `docs/bench-cpu-vs-torch.md`.

### 4.1 Determinism Lab (hero)
Sums 4,096 fixed float32 values in the browser with `Math.fround` after every add. The split-k column partitions the sum across the chosen thread count and combines partials in a random finish order; the `Numerics::Exact` column sums in ascending order. It counts distinct bit patterns per column. The page states that this shows the mechanism and does not measure any framework; the ojas property itself is `ojas-cpu/tests/exact_golden.rs` (thread counts 1, 2, 3, 7, 16, 18).

### 4.2 Guarantee Labs (tabbed)
* **Memory budget:** sequential `Budget::try_reserve` calls against a cap, with an optional `Budget::child` for the KV cache (parent charged first, released if the child refuses). Errors use the `CapacityExceeded` display text from `ojas-core/src/error.rs`.
* **No silent fallback:** `LoadModel` with `DeviceMetal` or `DeviceWgpu` on a host with or without the device, following `go/api.go` and `ojas-capi/src/load.rs`.
* **Panic firewall:** Load, Step, an engine panic, and Close, following `TestPoisonDropsSession` in `go/api_test.go` (`gusset.ErrPanic`, then `gusset.ErrPoisoned`, then "unknown model" for pre-panic ids).
* **Checked shapes & views:** BigInt shape arithmetic in `Tensor::zeros` order (`contiguous_strides`, `shape_product`, `contiguous_nbytes`) beside the wrapped 64-bit value, and `Tensor::narrow` windows over 64 bytes of storage with the `Tensor::window` error text.

### 4.3 Why ojas and developer docs
* **Why ojas:** six reasons, the author's account of the defects in `docs/audit.md` and the PyTorch measurements in `docs/pytorch-parity-plan.md` section 3, and what ojas is and is not ready for.
* **Developer docs (`#docs`):** quickstart, core concepts, feature reference, Go API reference, architecture and crates, status and limits, and contributing. The Rust and Go snippets were compiled against this tree on 2026-10-01, and the Rust output shown is from that run. The Go reference states what the Go calls (`LoadModel`, `OpenTrainer`, `TrainStep`, `GenerateGreedy` and the rest) do today, from the doc comments in `go/api.go`. (This page named `Load` and `Step`, which are not Go function names; `go/api.go:249` and `:449` are `LoadModel` and `TrainStep`.)

### 4.3a Reference library (`/reference/`)
Reference pages are rendered from the repository's own markdown, so they cannot drift from it: the `docs/*.md` files (design contracts, status and plans, the two benchmark documents, the seven audits) and one page per crate README, the Go package, the bench harness and the project README. `web-and-domain.md` itself and `WORKFLOWS.md` are excluded (`docSkip`, `scripts/sitegen/main.go:72`).

[`scripts/sitegen/main.go`](../scripts/sitegen/main.go) (Go, standard library only) writes `site/reference/`, `site/assets/reference-index.json` (which the ⌘K palette loads) and `site/sitemap.xml`. It writes nothing under `docs/`, and it fills the marked test-count spans in `README.md`, `docs/status.md`, `docs/backends.md` and `site/index.html` from `docs/data/test-runs.json`.

```bash
go run scripts/sitegen/main.go          # regenerate
go run scripts/sitegen/main.go -check   # fail if anything is stale
```

`-check` runs in `scripts/ci_local.sh`, in the `test` workflow and before every Firebase Hosting deploy (`deploy-pages.yml`), and generation fails if a markdown link points at nothing, is a `file://` or absolute path, or an image is not a tracked file. Crate pages exist only for workspace members. A new `docs/*.md` must be given a category in `docCategory`, or the generator stops. Mermaid diagrams are drawn in the browser by Mermaid 11.15.0 from cdnjs, loaded by `site/assets/reference.js` only on pages that have a diagram and pinned with its SRI hash. If the script cannot load, the diagram source stays visible. To upgrade, take the new version and its `sri` value from `https://api.cdnjs.com/libraries/mermaid/<version>?fields=sri` and edit both in `reference.js`.

### 4.4 Benchmarks
Both recorded runs from the final optimized table, selectable, with no single speedup stated:
* **Tiny step:** ojas CPU 22.5 µs in both runs; PyTorch 2.13 CPU 354 µs and 487 µs.
* **Larger step:** ojas CPU 0.462 ms and 0.455 ms; PyTorch 2.13 CPU 0.456 ms and 0.463 ms.
* **Breakdown:** the larger step's section clocks (linear backward 129.2 µs, linear forward 79.1 µs, and so on), plus the single-linear result where torch is faster.
