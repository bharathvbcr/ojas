package main

import (
	"encoding/json/v2"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// Run from the repository root:
//
//	go test scripts/sitegen/main.go scripts/sitegen/main_test.go

const fixtureRuns = `{
  "workspace": {"recorded": "2026-10-09", "commit": "abc1234", "host": "macOS", "command": "cargo test --workspace", "source": "fixture", "passed": 100, "failed": 1, "ignored": 4, "suites": 9},
  "per_crate": {
    "recorded": "2026-10-05", "host": "macOS", "command": "cargo test -p <crate>", "source": "fixture",
    "crates": [
      {"name": "ojas-a", "passed": 7, "ignored": 2},
      {"name": "ojas-b", "passed": 5, "note": "(feature off)"}
    ],
    "go": {"passed": 3, "failed": 0, "command": "go test ./..."}
  }
}`

func mustRuns(t *testing.T) *testRuns {
	t.Helper()
	r, err := parseTestRuns([]byte(fixtureRuns), "fixture")
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func newRenderer(src string, tracked ...string) *renderer {
	ts := trackedSet{}
	for _, f := range tracked {
		ts[f] = false
		for d := filepath.ToSlash(filepath.Dir(f)); d != "."; d = filepath.ToSlash(filepath.Dir(d)) {
			ts[d] = true
		}
	}
	return &renderer{tracked: ts, doc: &doc{Slug: "x", Src: src}, bySrc: map[string]*doc{}, ids: map[string]int{}}
}

func TestImageRendering(t *testing.T) {
	tracked := []string{"docs/brand/logo.png", "docs/x.md", "site/assets/ünï.svg"}
	cases := []struct{ name, in, want string }{
		{"site image is served by the site", "![chart](../site/assets/ünï.svg)",
			`<img src="../assets/ünï.svg" alt="chart" loading="lazy">`},
		{"title", `![chart](../site/assets/ünï.svg "Chart title")`,
			`<img src="../assets/ünï.svg" alt="chart" title="Chart title" loading="lazy">`},
		{"non-site tracked file loads from GitHub raw", "![logo](brand/logo.png)",
			`<img src="` + ghRaw + `docs/brand/logo.png" alt="logo" loading="lazy">`},
		{"external", "![x](https://example.com/a.png)", `<img src="https://example.com/a.png" alt="x" loading="lazy">`},
		{"alt is escaped", `![a <b> & "q"](../site/assets/ünï.svg)`,
			`<img src="../assets/ünï.svg" alt="a &lt;b&gt; &amp; &#34;q&#34;" loading="lazy">`},
		{"image inside a link keeps both", "[![logo](brand/logo.png)](x.md)",
			`<a href="` + ghBlob + `docs/x.md" rel="noopener"><img src="` + ghRaw + `docs/brand/logo.png" alt="logo" loading="lazy"></a>`},
		{"no literal bang", "see ![chart](../site/assets/ünï.svg) here",
			`see <img src="../assets/ünï.svg" alt="chart" loading="lazy"> here`},
		{"code span is untouched", "`![a](b.svg)`", "<code>![a](b.svg)</code>"},
	}
	for _, c := range cases {
		r := newRenderer("docs/page.md", tracked...)
		if got := r.inline(c.in); got != c.want {
			t.Errorf("%s:\n got  %s\n want %s", c.name, got, c.want)
		}
		if r.unresolved != 0 {
			t.Errorf("%s: unresolved = %d", c.name, r.unresolved)
		}
	}
}

func TestImageProblemsAreCounted(t *testing.T) {
	for _, in := range []string{
		"![x](missing.png)",
		"![x](../site/assets)", // a directory
		"![x](file:///Users/alice/a.png)",
		"![x](/Users/alice/a.png)",
		`![x](..\site\a.png)`,
	} {
		r := newRenderer("docs/page.md", "site/assets/a.png")
		r.inline(in)
		if r.unresolved != 1 {
			t.Errorf("%s: unresolved = %d, want 1", in, r.unresolved)
		}
	}
}

func TestLinksThatOnlyWorkOnOneMachineAreRejected(t *testing.T) {
	for _, target := range []string{
		"file:///Users/alice/Code/research/ojas/README.md",
		"FILE:///Users/alice/Code/research/ojas/README.md",
		"file://localhost/etc/passwd",
		"/Users/alice/Code/research/ojas/README.md",
		"/etc/hosts",
		`docs\architecture.md`,
		`C:\Users\x\a.md`,
	} {
		r := newRenderer("docs/page.md", "README.md", "docs/architecture.md")
		got := r.inline("[t](" + target + ")")
		if r.unresolved != 1 {
			t.Errorf("%s: unresolved = %d, want 1", target, r.unresolved)
		}
		if strings.Contains(got, "<a ") {
			t.Errorf("%s: rendered a link: %s", target, got)
		}
	}
}

func TestRelativeLinksWithAnchorsAndQueries(t *testing.T) {
	r := newRenderer("docs/page.md", "README.md", "docs/page.md", "docs/other.md", "ojas-core/src/lib.rs")
	r.bySrc["docs/other.md"] = &doc{Slug: "other", Src: "docs/other.md"}
	cases := map[string]string{
		"[a](other.md#sec)":                    `<a href="other.html#sec">a</a>`,
		"[a](../README.md#top)":                `<a href="` + ghBlob + `README.md#top" rel="noopener">a</a>`,
		"[a](../ojas-core/src/lib.rs?plain=1)": `<a href="` + ghBlob + `ojas-core/src/lib.rs?plain=1" rel="noopener">a</a>`,
		"[a](#local)":                          `<a href="#local">a</a>`,
		"[a](https://x.dev/p?q=1#f)":           `<a href="https://x.dev/p?q=1#f" rel="noopener">a</a>`,
		"[a](../ojas-core)":                    `<a href="` + ghTree + `ojas-core" rel="noopener">a</a>`,
	}
	for in, want := range cases {
		if got := r.inline(in); got != want {
			t.Errorf("%s:\n got  %s\n want %s", in, got, want)
		}
	}
	if r.unresolved != 0 {
		t.Errorf("unresolved = %d", r.unresolved)
	}
}

func TestFencedLinksAreNotRendered(t *testing.T) {
	r := newRenderer("docs/page.md")
	out := r.blocks(splitLines("```\n[a](file:///Users/x/y.md) ![i](z.png)\n```"))
	if r.unresolved != 0 {
		t.Fatalf("a link inside a code fence was resolved: unresolved = %d", r.unresolved)
	}
	if !strings.Contains(out, "[a](file:///Users/x/y.md) ![i](z.png)") {
		t.Fatalf("fence content changed: %s", out)
	}
}

func TestCountCommentsAreInvisibleInRenderedMarkdown(t *testing.T) {
	r := newRenderer("README.md")
	out := r.blocks(splitLines("<!--count:ws.passed-->100<!--/count--> tests\n\n<!--count:crates.list-->\n\n- `a`: 1 passed\n\n<!--/count-->\n\ndone"))
	if strings.Contains(out, "&lt;!--") || strings.Contains(out, "<!--") {
		t.Fatalf("a count marker leaked into the page: %s", out)
	}
	if !strings.Contains(out, "<p>100 tests</p>") || !strings.Contains(out, "<li><code>a</code>: 1 passed") || !strings.Contains(out, "<p>done</p>") {
		t.Fatalf("unexpected output: %s", out)
	}
}

func TestWorkspaceMembers(t *testing.T) {
	got, err := workspaceMembers(`[workspace]
resolver = "2"
members = [
    "ojas-core",
    "ojas-cpu", # trailing comment with "quotes"
    # "ojas-removed",
    "ojas-model",
]
exclude = ["bench"]
`)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Join(got, ",") != "ojas-core,ojas-cpu,ojas-model" {
		t.Fatalf("members = %v", got)
	}
	if _, err := workspaceMembers("[package]\nname = \"x\"\n"); err == nil {
		t.Fatal("a manifest without members must fail, not yield no crates")
	}
}

// scratchRepo writes files into a fresh git repository and makes it the working
// directory, the way sitegen runs from the repository root.
func scratchRepo(t *testing.T, files map[string]string) {
	t.Helper()
	dir := t.TempDir()
	for name, body := range files {
		p := filepath.Join(dir, filepath.FromSlash(name))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for _, args := range [][]string{{"init", "-q"}, {"add", "-A"}} {
		cmd := exec.Command("git", args...)
		cmd.Dir = dir
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, out)
		}
	}
	t.Chdir(dir)
}

const fixtureCaps = `{
  "attention": {
    "gqa_training_supported": true,
    "metal_causal_max_head_dim": 512,
    "metal_general_max_head_dim": 256,
    "wgpu_max_head_dim": 256
  },
  "autocast_mode": {
    "non_exhaustive": false,
    "variants": ["Off", "Bf16", "F16", "Fp8"]
  },
  "backends": {
    "external": {},
    "implementations": {
      "cpu": {
        "crate": "ojas-cpu",
        "implemented": 110,
        "refusing_defaults": [],
        "trait_defaults": ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"]
      },
      "metal": {
        "crate": "ojas-metal",
        "implemented": 118,
        "refusing_defaults": ["group_norm_backward"],
        "trait_defaults": ["autocast_region", "group_norm_backward"]
      },
      "wgpu": {
        "crate": "ojas-wgpu",
        "implemented": 60,
        "refusing_defaults": ["group_norm_backward"],
        "trait_defaults": [
          "m01","m02","m03","m04","m05","m06","m07","m08","m09","m10",
          "m11","m12","m13","m14","m15","m16","m17","m18","m19","m20",
          "m21","m22","m23","m24","m25","m26","m27","m28","m29","m30",
          "m31","m32","m33","m34","m35","m36","m37","m38","m39","m40",
          "m41","m42","m43","m44","m45","m46","m47","m48","m49","m50",
          "m51","m52","m53","m54","m55","m56","m57","m58","m59","m60"
        ]
      }
    },
    "refusing_trait_defaults": ["group_norm_backward"],
    "total_methods": 120
  },
  "dtype": {
    "non_exhaustive": true,
    "variants": ["F32", "Bf16", "F16", "U32", "F64", "I8", "I16", "I32", "I64", "U8", "Bool", "Fp8E4M3", "Fp8E5M2"]
  },
  "extensions": [
    {
      "checkout_path": "code/research/sparsl",
      "declared_by": [],
      "name": "sparsl",
      "repo": "github.com/bharathvbcr/sparsl",
      "wired_in_workspace": false
    }
  ],
  "schema_version": 1,
  "siblings": [
    {
      "checkout_path": "code/devtools/gusset",
      "declared_by": ["ojas-capi"],
      "name": "gusset",
      "repo": "github.com/bharathvbcr/gusset",
      "required": true
    },
    {
      "checkout_path": "code/research/tessl",
      "declared_by": ["ojas-metal"],
      "name": "tessl",
      "repo": "github.com/bharathvbcr/tessl",
      "required": true
    }
  ]
}`

func baseFiles() map[string]string {
	return map[string]string{
		"Cargo.toml":                                    "[workspace]\nmembers = [\"ojas-a\"]\n",
		"docs/data/test-runs.json":                      fixtureRuns,
		"docs/data/capabilities.json":                   fixtureCaps,
		"README.md":                                     "# Project\n\nTests: <!--count:ws.passed-->0<!--/count-->. Ops: <!--cap:backend.total-->0<!--/cap-->.\n\n| [`ojas-a`](ojas-a) | sample crate |\n| :--- | :--- |\n",
		"docs/status.md":                                "# Status\n\n<!--count:ws.line-->0<!--/count-->\n",
		"docs/backends.md":                              "# Backends\n\n| a | <!--count:crate.ojas-a-->0<!--/count--> | <!--cap:backend.metal.implemented-->0<!--/cap--> |\n| - | - | - |\n",
		"docs/op-coverage.md":                           "# Op Coverage\n\nTotal: <!--cap:backend.total-->0<!--/cap-->.\n",
		"docs/modular-extensions.md":                    "# Extensions\n\n<!--cap:extensions.sparsl.interop_note-->old<!--/cap-->\n",
		"docs/handbook/README.md":                       "# Handbook\n\nGuide index.\n",
		"docs/handbook/limitations-and-known-issues.md": "# Limitations\n\nMetal: <!--cap:backend.metal.implemented-->0<!--/cap--> / <!--cap:backend.total-->0<!--/cap-->.\n",
		"docs/handbook/using-ojas.md":                   "# Using ojas\n\n<!--snippet:handbook_autograd-->\n```rust\nold\n```\n<!--/snippet-->\n",
		"ojas-autograd/examples/landing_quickstart.rs":  "fn main() { println!(\"landing\"); }\n",
		"ojas-autograd/examples/handbook_autograd.rs":   "fn main() { println!(\"handbook\"); }\n",
		"site/index.html":                               "<p><!--count:ws.passed-->0<!--/count--> and <!--count:go.passed-->3<!--/count--> and <!--cap:siblings.required_names-->old<!--/cap--></p>\n<script>const s = /*snippet:landing_rust*/`old`/*/snippet*/;</script>\n",
		"ojas-a/README.md":                              "# ojas-a\n\nA workspace crate with a long enough description to become the page summary.\n",
		"ojas-wgpu/README.md":                           "# ojas-wgpu\n\nCounts: <!--count:crate.ojas-a-->0<!--/count-->.\n",
		"bench/README.md":                               "# bench\n\nNot a workspace member, so it gets no crate page of its own here.\n",
		"go/README.md":                                  "# go\n\nNot a workspace member either, so no crate page is generated for it.\n",
		"notes/README.md":                               "# notes\n\nAlso not a workspace member, so it is reached by a GitHub link only.\n",
		"site/assets/ojas.css": `:root {
  --ojas-accent-fill: #e11d48;
  --ojas-accent-fill-hover: #be123c;
  --ojas-accent-ink: #ffffff;
}
.skip-link {
  background-color: var(--ojas-accent-fill);
  color: var(--ojas-accent-ink);
}
.skip-link:hover {
  background-color: var(--ojas-accent-fill-hover);
}
`,
		"site/assets/plots/p.svg": "<svg/>",
	}
}

func TestOnlyWorkspaceMembersGetCratePages(t *testing.T) {
	scratchRepo(t, baseFiles())
	tracked, err := loadTracked()
	if err != nil {
		t.Fatal(err)
	}
	members, err := workspaceMembersFile("Cargo.toml")
	if err != nil {
		t.Fatal(err)
	}
	docs, err := collect(tracked, members)
	if err != nil {
		t.Fatal(err)
	}
	var slugs []string
	for _, d := range docs {
		slugs = append(slugs, d.Slug)
	}
	got := strings.Join(slugs, ",")
	for _, bad := range []string{"crate-bench", "crate-go", "crate-notes"} {
		if strings.Contains(got, bad) {
			t.Errorf("%s must not be a crate page: %s", bad, got)
		}
	}
	for _, want := range []string{"crate-ojas-a", "readme", "status", "backends"} {
		if !strings.Contains(got, want) {
			t.Errorf("missing page %s: %s", want, got)
		}
	}
}

func TestRunWritesThenChecks(t *testing.T) {
	scratchRepo(t, baseFiles())
	if err := run(true); err == nil {
		t.Fatal("-check passed on a tree whose generated files are missing")
	}
	if err := run(false); err != nil {
		t.Fatal(err)
	}
	if err := run(true); err != nil {
		t.Fatalf("-check failed right after generating: %v", err)
	}
	for _, p := range []string{"docs/reference", "docs/index.html", "docs/assets"} {
		if _, err := os.Stat(p); err == nil {
			t.Errorf("%s was created: docs/ must not carry a mirror of site/", p)
		}
	}
	b, err := os.ReadFile("site/index.html")
	if err != nil {
		t.Fatal(err)
	}
	if want := "<p><!--count:ws.passed-->100<!--/count--> and <!--count:go.passed-->3<!--/count--> and <!--cap:siblings.required_names-->ojas, tessl, and gusset<!--/cap--></p>\n<script>const s = /*snippet:landing_rust*/`fn main() { println!(\"landing\"); }`/*/snippet*/;</script>\n"; string(b) != want {
		t.Fatalf("site/index.html = %q, want %q", b, want)
	}
}

func TestCheckValidatesSiteIndexNumbers(t *testing.T) {
	scratchRepo(t, baseFiles())
	if err := run(false); err != nil {
		t.Fatal(err)
	}
	b, _ := os.ReadFile("site/index.html")
	if err := os.WriteFile("site/index.html", []byte(strings.Replace(string(b), ">100<", ">1510<", 1)), 0o644); err != nil {
		t.Fatal(err)
	}
	err := run(true)
	if err == nil || !strings.Contains(err.Error(), "site/index.html") {
		t.Fatalf("a hand-edited count in site/index.html must fail -check, got %v", err)
	}
	if err := run(false); err != nil {
		t.Fatal(err)
	}
	if err := run(true); err != nil {
		t.Fatalf("regenerating did not repair site/index.html: %v", err)
	}
}

func TestCheckFailsOnFileLinksAndAbsolutePaths(t *testing.T) {
	for _, link := range []string{
		"file:///Users/alice/Code/research/ojas/ojas-a",
		"/Users/alice/Code/research/ojas/ojas-a",
	} {
		files := baseFiles()
		files["README.md"] += "\nSee [the crate](" + link + ").\n"
		scratchRepo(t, files)
		for _, check := range []bool{true, false} {
			err := run(check)
			if err == nil || !strings.Contains(err.Error(), "point at nothing") {
				t.Errorf("%s (check=%v): got %v, want a failure", link, check, err)
			}
		}
	}
}

func TestMarkerWithoutCountsIsAnError(t *testing.T) {
	files := baseFiles()
	files["site/index.html"] = "<p>1510 tests, typed by hand</p>\n"
	scratchRepo(t, files)
	err := run(false)
	if err == nil || !strings.Contains(err.Error(), "no count markers") {
		t.Fatalf("got %v", err)
	}
}

// A count typed into a count-bearing source outside a span is never rewritten
// from the run file, so it goes stale without notice. Generation and -check
// must both refuse it.
func TestUnmarkedCountInACountFileIsAnError(t *testing.T) {
	for name, line := range map[string]string{
		"bare":         "Run: 12 passed.\n",
		"tests passed": "The old run: 1,991 tests passed.\n",
		"ratio":        "Verified (12/12 passed).\n",
		"failed":       "and 1 failed\n",
		"ignored":      "with 50 ignored\n",
		"in html":      "<p>87 passed</p>\n",
	} {
		t.Run(name, func(t *testing.T) {
			files := baseFiles()
			files["docs/status.md"] += "\n" + line
			scratchRepo(t, files)
			for _, check := range []bool{true, false} {
				err := run(check)
				if err == nil || !strings.Contains(err.Error(), "unmarked count") {
					t.Errorf("check=%v: got %v, want an unmarked count error", check, err)
				}
			}
		})
	}
}

const countsInput = "a <!--count:ws.passed-->X<!--/count--> b <!--count:ws.line-->Y<!--/count-->\n" +
	"| <!--count:crate.ojas-a-->?<!--/count--> | <!--count:crate.ojas-b-->?<!--/count--> | <!--count:crate.ojas-a.passed-->?<!--/count-->\n" +
	"<!--count:crates.list-->\nstale\n<!--/count-->\n" +
	"<!--count:crates.sum-->0<!--/count--> <!--count:go.passed-->0<!--/count--> <!--count:ws.date-->d<!--/count--> <!--count:crates.date-->d<!--/count-->\n"

const countsGolden = "a <!--count:ws.passed-->100<!--/count--> b <!--count:ws.line-->100 passed, 1 failed, 4 ignored, 9 suites<!--/count-->\n" +
	"| <!--count:crate.ojas-a-->7 passed, 2 ignored<!--/count--> | <!--count:crate.ojas-b-->5 passed (feature off)<!--/count--> | <!--count:crate.ojas-a.passed-->7<!--/count-->\n" +
	"<!--count:crates.list-->\n\n- `ojas-a`: 7 passed, 2 ignored\n- `ojas-b`: 5 passed (feature off)\n\n<!--/count-->\n" +
	"<!--count:crates.sum-->12<!--/count--> <!--count:go.passed-->3<!--/count--> <!--count:ws.date-->2026-10-09<!--/count--> <!--count:crates.date-->2026-10-05<!--/count-->\n"

func TestCountBlockGenerationGolden(t *testing.T) {
	got, n, err := applyCounts(countsInput, mustRuns(t))
	if err != nil {
		t.Fatal(err)
	}
	if n != 10 {
		t.Errorf("spans = %d, want 10", n)
	}
	if got != countsGolden {
		t.Errorf("got:\n%s\nwant:\n%s", got, countsGolden)
	}
	again, _, err := applyCounts(got, mustRuns(t))
	if err != nil || again != got {
		t.Errorf("generation is not idempotent: %v", err)
	}
}

func TestCountKeysFailLoudly(t *testing.T) {
	for _, in := range []string{
		"<!--count:ws.nope-->1<!--/count-->",
		"<!--count:crate.ojas-missing-->1<!--/count-->",
		"<!--count:crate.ojas-missing.passed-->1<!--/count-->",
	} {
		if _, _, err := applyCounts(in, mustRuns(t)); err == nil {
			t.Errorf("%s: no error", in)
		}
	}
}

func TestParseTestRunsRejectsBadFiles(t *testing.T) {
	good := fixtureRuns
	bad := map[string]string{
		"unknown field":   strings.Replace(good, `"suites": 9`, `"suites": 9, "extra": 1`, 1),
		"zero passed":     strings.Replace(good, `"passed": 100`, `"passed": 0`, 1),
		"missing commit":  strings.Replace(good, `"commit": "abc1234", `, ``, 1),
		"duplicate crate": strings.Replace(good, `"ojas-b"`, `"ojas-a"`, 1),
		"negative":        strings.Replace(good, `"ignored": 4`, `"ignored": -4`, 1),
		"trailing data":   good + `{}`,
		"not json":        `passed: 100`,
	}
	for name, body := range bad {
		if _, err := parseTestRuns([]byte(body), name); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestRecordedRunFileIsValid(t *testing.T) {
	t.Chdir("../..")
	r, err := loadTestRuns(testRunsPath)
	if err != nil {
		t.Fatal(err)
	}
	if r.sumPassed() <= 0 {
		t.Fatal("recorded run file has no per-crate counts")
	}
	for _, p := range countFiles {
		raw, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		if _, n, err := applyCounts(string(raw), r); err != nil || n == 0 {
			t.Errorf("%s: spans=%d err=%v", p, n, err)
		}
	}
}

func TestLinkToUntrackedFileIsRejected(t *testing.T) {
	// A file ignored by git exists on a developer's disk and not in CI, so the
	// link must fail here too.
	r := newRenderer("docs/page.md", "docs/page.md")
	got := r.inline("[a](../target-lane/notes.md)")
	if r.unresolved != 1 || strings.Contains(got, "<a ") {
		t.Fatalf("unresolved = %d, rendered %s", r.unresolved, got)
	}
}

// ---------------------------------------------------------------- adversarial cases
//
// Each test below pins a way the pipeline accepts input it should refuse or
// misread, found by attacking the implementation rather than its happy path.

// A run file that omits a count must not read as that count being zero:
// "failed" absent would publish "0 failed" for a run that recorded nothing.
func TestAdvRunFileMissingFieldsAreRejected(t *testing.T) {
	cases := map[string]string{
		"workspace.failed absent":  strings.Replace(fixtureRuns, `"failed": 1, `, "", 1),
		"workspace.ignored absent": strings.Replace(fixtureRuns, `"ignored": 4, `, "", 1),
		"crate passed absent":      strings.Replace(fixtureRuns, `"passed": 7, "ignored": 2`, `"ignored": 2`, 1),
		"go passed absent":         strings.Replace(fixtureRuns, `"passed": 3, "failed": 0, `, "", 1),
		"duplicate key, last wins": strings.Replace(fixtureRuns, `"passed": 100`, `"passed": 100, "passed": 5`, 1),
	}
	for name, js := range cases {
		if js == fixtureRuns {
			t.Fatalf("%s: mutation did not apply", name)
		}
		if _, err := parseTestRuns([]byte(js), "x"); err == nil {
			t.Errorf("%s: parseTestRuns accepted it", name)
		}
	}
}

// An open marker without its close, or markers nested in each other, must fail
// loudly: today the first is ignored (the number stays hand-typed and stale) and
// the second collapses into one span plus an orphan close marker.
func TestAdvMalformedCountSpansFail(t *testing.T) {
	for name, in := range map[string]string{
		"open without close":   "<!--count:ws.passed-->1 and <!--count:ws.failed-->2<!--/count-->",
		"nested spans":         "<!--count:ws.passed-->1<!--count:ws.failed-->2<!--/count-->z<!--/count-->",
		"close without open":   "x<!--/count--> <!--count:ws.passed-->1<!--/count-->",
		"spaced marker is not": "<!-- count:ws.passed -->1<!--/count--> <!--count:ws.failed-->2<!--/count-->",
	} {
		if _, _, err := applyCounts(in, mustRuns(t)); err == nil {
			t.Errorf("%s: applyCounts accepted %q", name, in)
		}
	}
}

// Machine-local targets written in any markdown link form must fail -check, not
// only the inline [t](target) form.
func TestAdvMachineLocalLinksInOtherSyntaxFailCheck(t *testing.T) {
	for name, md := range map[string]string{
		"reference definition":     "See [x].\n\n[x]: file:///Users/alice/Code/research/ojas/ojas-a\n",
		"reference def, absolute":  "See [x].\n\n[x]: /Users/alice/Code/research/ojas/ojas-a\n",
		"autolink":                 "See <file:///Users/alice/Code/research/ojas/ojas-a>.\n",
		"raw html anchor":          "See <a href=\"file:///Users/alice/Code/research/ojas/ojas-a\">crate</a>.\n",
		"angle-bracket target":     "See [x](<file:///Users/alice/Code/research/ojas/ojas-a>).\n",
		"raw html img (non-block)": "See <img src=\"/Users/alice/a.png\"> inline.\n",
	} {
		files := baseFiles()
		files["README.md"] += "\n" + md
		scratchRepo(t, files)
		if err := run(false); err == nil {
			t.Errorf("%s: sitegen accepted it", name)
		}
	}
}

// Valid CommonMark targets for a tracked file with a space in its name:
// percent-encoding and <...>. Both are reported as dead or rendered as literal
// text today.
func TestAdvEncodedAndAngleTargetsResolve(t *testing.T) {
	for name, target := range map[string]string{
		"percent-encoded": "bench/my%20doc.md",
		"percent-utf8":    "bench/%C3%BCn%C3%AF.md",
		"angle brackets":  "<bench/my doc.md>",
	} {
		files := baseFiles()
		files["bench/my doc.md"] = "# a\n"
		files["bench/ünï.md"] = "# b\n"
		files["README.md"] += "\nSee [x](" + target + ").\n"
		scratchRepo(t, files)
		if err := run(false); err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		b, _ := os.ReadFile("site/reference/readme.html")
		if strings.Contains(string(b), "[x](") || strings.Contains(string(b), ">x</code>") {
			t.Errorf("%s: link was not rendered as a link", name)
		}
	}
}

// The members list must be read as TOML: comments (even ones containing `]`),
// default-members, and literal strings do not change which crates are members.
func TestAdvWorkspaceMembersParsing(t *testing.T) {
	cases := []struct{ name, toml, want string }{
		{"default-members first", "[workspace]\ndefault-members = [\"b\"]\nmembers = [\"a\", \"b\"]\n", "a,b"},
		{"commented members line first", "[workspace]\n# members = [\"zzz\"]\nmembers = [\"a\"]\n", "a"},
		{"bracket in a trailing comment", "[workspace]\nmembers = [\n  \"a\", # see [x]\n  \"b\",\n]\n", "a,b"},
		{"literal string", "[workspace]\nmembers = [\"a\", 'b']\n", "a,b"},
	}
	for _, c := range cases {
		got, err := workspaceMembers(c.toml)
		if err != nil || strings.Join(got, ",") != c.want {
			t.Errorf("%s: got %q err %v, want %s", c.name, got, err, c.want)
		}
	}
}

// A glob member ("ojas-*", "crates/*") is valid Cargo. Silently producing no crate
// pages for it would publish a library with the crates section missing.
func TestAdvGlobMembersAreNotSilentlyDropped(t *testing.T) {
	files := baseFiles()
	files["Cargo.toml"] = "[workspace]\nmembers = [\"ojas-*\"]\n"
	// A glob matches the directories that hold a Cargo.toml.
	files["ojas-a/Cargo.toml"] = "[package]\nname = \"ojas-a\"\n"
	scratchRepo(t, files)
	if err := run(false); err != nil {
		t.Fatalf("a glob member that matches a crate must generate its page: %v", err)
	}
	page, err := os.ReadFile("site/reference/crate-ojas-a.html")
	if err != nil {
		t.Fatalf("glob member produced no crate page: %v", err)
	}
	if !strings.Contains(string(page), "A workspace crate with a long enough description") {
		t.Errorf("the glob member's page does not carry its README")
	}
}

// A glob that matches no crate directory is an error that names the pattern,
// never an empty crates section. This is the path the test above used to
// take silently: its fixture had no Cargo.toml for the glob to match.
func TestAdvGlobMemberMatchingNothingFailsLoudly(t *testing.T) {
	files := baseFiles()
	files["Cargo.toml"] = "[workspace]\nmembers = [\"ojas-*\"]\n"
	scratchRepo(t, files)
	err := run(false)
	if err == nil {
		t.Fatalf("a glob that matches no crate directory generated the site")
	}
	if !strings.Contains(err.Error(), "matches no crate directory") || !strings.Contains(err.Error(), "ojas-*") {
		t.Errorf("the refusal does not name the pattern and the cause: %v", err)
	}
}

// A page slug must be a single file name: a nested member path would write
// into a subdirectory that orphan cleanup never looks in.
func TestAdvNestedMemberSlugIsAFileName(t *testing.T) {
	files := baseFiles()
	files["Cargo.toml"] = "[workspace]\nmembers = [\"crates/a\"]\n"
	files["README.md"] += "| [`crates/a`](crates/a) | nested crate |\n"
	files["crates/a/README.md"] = "# a\n\nNested workspace member with a long enough description for a summary.\n"
	scratchRepo(t, files)
	if err := run(false); err != nil {
		t.Fatalf("a nested member must generate its page: %v", err)
	}
	if _, err := os.Stat("site/reference/crate-crates"); err == nil {
		t.Errorf("a slash in the slug created a subdirectory site/reference/crate-crates")
	}
	// The slash becomes a dash: one file, named for the whole path.
	page, err := os.ReadFile("site/reference/crate-crates-a.html")
	if err != nil {
		t.Fatalf("the nested member has no crate-crates-a page: %v", err)
	}
	if !strings.Contains(string(page), "Nested workspace member") {
		t.Errorf("the nested member's page does not carry its README")
	}
}

// An image whose alt text contains brackets must still be an image (or fail).
func TestAdvNestedBracketAltImage(t *testing.T) {
	r := newRenderer("docs/page.md", "site/assets/a.png")
	got := r.inline("![a [b]](../site/assets/a.png)")
	if strings.Contains(got, "![") {
		t.Errorf("image left as literal markdown: %s", got)
	}
}

func TestTableRowsWithAnUnescapedPipeAreCounted(t *testing.T) {
	header := []string{"| a | b | c |", "|---|---|---|"}
	for _, tc := range []struct {
		row    string
		ragged int
	}{
		{"| 1 | 2 | 3 |", 0},
		{"| 1 | `a|b` | 3 |", 0},  // a pipe inside code is part of the cell
		{`| 1 | x \| y | 3 |`, 0}, // an escaped pipe is part of the cell
		{"| 1 | |x| | 3 |", 1},    // an unescaped one splits it
		{"| 1 | 2 |", 1},          // a short row
		{"| 1 | 2 | 3 | 4 |", 1},  // a long row
	} {
		r := newRenderer("docs/page.md", "site/assets/a.png")
		r.table(append(append([]string{}, header...), tc.row))
		if r.ragged != tc.ragged {
			t.Errorf("%s: ragged = %d, want %d", tc.row, r.ragged, tc.ragged)
		}
	}
}

// Counts inside a span, and words that only look like counts, are not hits;
// a hit names the source line, counted across multi-line spans.
func TestUnmarkedCountsSkipsSpansAndNonCounts(t *testing.T) {
	in := "<!--count:ws.line-->1 passed, 0 failed<!--/count--> tests passed, 2 passes, 3 passing\n" +
		"<!--count:crates.list-->\n\n- a: 9 passed\n\n<!--/count-->\n" +
		"v2 passed review; weight decay 0.1, passed explicitly; 4 ignored\n"
	got := unmarkedCounts(in)
	want := []string{`line 7: "4 ignored"`}
	if strings.Join(got, "|") != strings.Join(want, "|") {
		t.Fatalf("got %q, want %q", got, want)
	}
}

func TestTopBarWrapsForReflow(t *testing.T) {
	got := topBar()
	for _, want := range []string{
		"min-h-16",
		"flex-wrap",
		`aria-label="Site"`,
		`aria-current="page"`,
	} {
		if !strings.Contains(got, want) {
			t.Errorf("topBar() missing %q:\n%s", want, got)
		}
	}
	if strings.Contains(got, " h-16 ") {
		t.Errorf("topBar() still uses fixed h-16:\n%s", got)
	}
}

func TestPageHTMLBreadcrumbLandmark(t *testing.T) {
	d := &doc{
		Slug:  "architecture",
		Src:   "docs/architecture.md",
		Cat:   "design",
		Title: "Architecture",
		Desc:  "How the engine is structured.",
		Body:  "<h1>Architecture</h1>\n",
	}
	got := pageHTML(d, []*doc{d}, nil, nil)
	want := `<nav class="ref-crumb" aria-label="Breadcrumb"><a href="./">Reference</a> <span aria-hidden="true">/</span> Design and contracts</nav>`
	if !strings.Contains(got, want) {
		t.Errorf("pageHTML() missing semantic breadcrumb %q", want)
	}
	if strings.Contains(got, `<p class="ref-crumb">`) {
		t.Errorf("pageHTML() should not render breadcrumb as <p class=\"ref-crumb\">")
	}

	idx := indexHTML([]*doc{d})
	if !strings.Contains(idx, `<p class="ref-crumb">Reference</p>`) {
		t.Errorf("indexHTML() should keep plain <p class=\"ref-crumb\">Reference</p>")
	}
	if strings.Contains(idx, `aria-label="Breadcrumb"`) {
		t.Errorf("indexHTML() should not emit an empty Breadcrumb landmark")
	}
}

func TestInlineLinkUnderlineStyles(t *testing.T) {
	t.Chdir("../..")

	ojasCSS, err := os.ReadFile("site/assets/ojas.css")
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		"--ojas-inline-link-offset: 2px;",
		"--ojas-inline-link-hover: #ffffff;",
		".ojas-inline-link {",
		"text-decoration: underline;",
		"text-underline-offset: var(--ojas-inline-link-offset);",
	} {
		if !strings.Contains(string(ojasCSS), want) {
			t.Errorf("site/assets/ojas.css missing %q", want)
		}
	}

	refCSS, err := os.ReadFile("site/assets/reference.css")
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		".ref-crumb a { text-decoration: underline; text-underline-offset: var(--ojas-inline-link-offset); }",
		".ref-crumb a:hover { color: var(--ojas-inline-link-hover); }",
	} {
		if !strings.Contains(string(refCSS), want) {
			t.Errorf("site/assets/reference.css missing %q", want)
		}
	}

	indexHTMLBytes, err := os.ReadFile("site/index.html")
	if err != nil {
		t.Fatal(err)
	}
	wantFooterLink := `Designed by <a href="https://bharath.vbcr.dev/" class="ojas-inline-link hover:text-white transition">Bharath Chandra Vaddaram</a>`
	if !strings.Contains(string(indexHTMLBytes), wantFooterLink) {
		t.Errorf("site/index.html missing .ojas-inline-link on footer author link: want %q", wantFooterLink)
	}
}

func TestMermaidA11yDirectivesPassAndRenderFigcaption(t *testing.T) {
	cases := []struct {
		name      string
		md        string
		wantTitle string
	}{
		{
			name:      "single-line accTitle and accDescr",
			md:        "```mermaid\nflowchart LR\n    accTitle: Architecture & flow\n    accDescr: Shows data flowing from input to output.\n    A --> B\n```",
			wantTitle: "Architecture &amp; flow",
		},
		{
			name:      "multi-line accDescr block",
			md:        "```mermaid\nsequenceDiagram\n    accTitle: Request lifecycle\n    accDescr {\n        Client sends a request\n        and server responds.\n    }\n    A->>B: ping\n```",
			wantTitle: "Request lifecycle",
		},
		{
			name:      "inline brace accDescr block",
			md:        "```mermaid\nstateDiagram-v2\n    accTitle: Job states\n    accDescr { Transitions from idle to done. }\n    [*] --> Done\n```",
			wantTitle: "Job states",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := newRenderer("docs/architecture.md")
			out := r.blocks(splitLines(tc.md))
			if r.unlabeledDiagrams != 0 {
				t.Fatalf("unlabeledDiagrams = %d, want 0", r.unlabeledDiagrams)
			}
			if !strings.Contains(out, `aria-labelledby="diagram-1-title"`) {
				t.Errorf("missing aria-labelledby on figure: %s", out)
			}
			wantCap := `<figcaption id="diagram-1-title">` + tc.wantTitle + `</figcaption>`
			if !strings.Contains(out, wantCap) {
				t.Errorf("missing figcaption %q in:\n%s", wantCap, out)
			}
		})
	}
}

func TestMermaidMissingA11yDirectivesFail(t *testing.T) {
	cases := map[string]string{
		"missing both":          "```mermaid\nflowchart LR\n    A --> B\n```",
		"missing accDescr":      "```mermaid\nflowchart LR\n    accTitle: Only title\n    A --> B\n```",
		"missing accTitle":      "```mermaid\nflowchart LR\n    accDescr: Only description.\n    A --> B\n```",
		"empty accTitle":        "```mermaid\nflowchart LR\n    accTitle:\n    accDescr: Has description.\n    A --> B\n```",
		"empty accDescr":        "```mermaid\nflowchart LR\n    accTitle: Has title\n    accDescr:   \n    A --> B\n```",
		"empty multiline descr": "```mermaid\nflowchart LR\n    accTitle: Has title\n    accDescr {\n    }\n    A --> B\n```",
	}
	for name, md := range cases {
		t.Run(name, func(t *testing.T) {
			r := newRenderer("docs/architecture.md")
			r.blocks(splitLines(md))
			if r.unlabeledDiagrams != 1 {
				t.Fatalf("unlabeledDiagrams = %d, want 1", r.unlabeledDiagrams)
			}
		})
	}
}

func TestRunRejectsUnlabeledMermaidBlocks(t *testing.T) {
	for name, block := range map[string]string{
		"missing both":     "```mermaid\nflowchart LR\n    A --> B\n```\n",
		"missing accDescr": "```mermaid\nflowchart LR\n    accTitle: Flow\n    A --> B\n```\n",
		"missing accTitle": "```mermaid\nflowchart LR\n    accDescr: A leads to B.\n    A --> B\n```\n",
	} {
		t.Run(name, func(t *testing.T) {
			files := baseFiles()
			files["README.md"] += "\n" + block
			scratchRepo(t, files)
			for _, check := range []bool{true, false} {
				err := run(check)
				if err == nil || !strings.Contains(err.Error(), "accTitle") || !strings.Contains(err.Error(), "accDescr") {
					t.Errorf("check=%v: got %v, want error mentioning accTitle and accDescr", check, err)
				}
			}
		})
	}

	// Confirm that a labeled mermaid block passes both generate and -check.
	files := baseFiles()
	files["README.md"] += "\n```mermaid\nflowchart LR\n    accTitle: Simple flow\n    accDescr: Node A connects to node B.\n    A --> B\n```\n"
	scratchRepo(t, files)
	if err := run(false); err != nil {
		t.Fatalf("labeled mermaid block failed run(false): %v", err)
	}
	if err := run(true); err != nil {
		t.Fatalf("labeled mermaid block failed run(true): %v", err)
	}
}

func TestTopBarHasUnifiedMobileDrawerWithAllLinks(t *testing.T) {
	bar := topBar()
	for _, want := range []string{
		`id="menuBtn"`,
		`aria-expanded="false"`,
		`aria-controls="mobileNav"`,
		`aria-label="Open menu"`,
		`id="mobileNav"`,
		`grid-cols-2`,
	} {
		if !strings.Contains(bar, want) {
			t.Errorf("topBar() missing %q", want)
		}
	}
	idx := strings.Index(bar, `id="mobileNav"`)
	if idx == -1 {
		t.Fatal("topBar() missing #mobileNav")
	}
	drawer := bar[idx:]
	for _, link := range []string{">Labs</a>", ">Benchmarks</a>", ">Guide</a>", ">Reference</a>", ">GitHub</a>"} {
		if !strings.Contains(drawer, link) {
			t.Errorf("#mobileNav missing link %q", link)
		}
	}
}

func TestCapabilitiesSchemaAndSpans(t *testing.T) {
	caps, err := parseCapabilities([]byte(fixtureCaps), "fixture")
	if err != nil {
		t.Fatalf("valid fixtureCaps failed: %v", err)
	}
	got, n, err := applyCapsWith(
		"Metal <!--cap:backend.metal.implemented-->0<!--/cap-->/<!--cap:backend.total-->0<!--/cap--> (<!--cap:siblings.required_names-->x<!--/cap-->)",
		caps,
		func(v string) string { return v },
	)
	if err != nil {
		t.Fatalf("applyCapsWith: %v", err)
	}
	if n != 3 {
		t.Fatalf("n = %d, want 3", n)
	}
	want := "Metal <!--cap:backend.metal.implemented-->118<!--/cap-->/<!--cap:backend.total-->120<!--/cap--> (<!--cap:siblings.required_names-->ojas, tessl, and gusset<!--/cap-->)"
	if got != want {
		t.Fatalf("got %q, want %q", got, want)
	}

	// Reject malformed or unknown capability spans.
	for _, bad := range []string{
		"<!--cap:backend.total-->120",
		"<!--/cap-->",
		"<!--cap:backend.total--><!--cap:backend.total-->120<!--/cap--><!--/cap-->",
		"<!--cap:unknown.key-->0<!--/cap-->",
	} {
		if _, _, err := applyCapsWith(bad, caps, func(v string) string { return v }); err == nil {
			t.Errorf("expected error for %q", bad)
		}
	}

	// Reject schema violations.
	badJSON := strings.Replace(fixtureCaps, `"schema_version": 1`, `"schema_version": 2`, 1)
	if _, err := parseCapabilities([]byte(badJSON), "bad-version"); err == nil {
		t.Errorf("expected error for unsupported schema_version")
	}
	badCount := strings.Replace(fixtureCaps, `"implemented": 118`, `"implemented": 117`, 1)
	if _, err := parseCapabilities([]byte(badCount), "bad-count"); err == nil {
		t.Errorf("expected error when implemented + trait_defaults != total_methods")
	}
}

// The optional "metal" entry: absent is valid (xtask emits only the in-tree
// backends), and present is held to the same shape and count rules as cpu
// and wgpu, since backend.metal.* spans render from it.
func TestCapabilitiesValidatesEveryPresentBackend(t *testing.T) {
	const metalBlock = `      "metal": {
        "crate": "ojas-metal",
        "implemented": 118,
        "refusing_defaults": ["group_norm_backward"],
        "trait_defaults": ["autocast_region", "group_norm_backward"]
      },
`
	if !strings.Contains(fixtureCaps, metalBlock) {
		t.Fatal("fixtureCaps no longer carries the metal block this test edits")
	}

	noMetal := strings.Replace(fixtureCaps, metalBlock, "", 1)
	caps, err := parseCapabilities([]byte(noMetal), "no-metal")
	if err != nil {
		t.Fatalf("a document without the optional metal entry must parse: %v", err)
	}
	if got, err := caps.value("backend.cpu.implemented"); err != nil || got != "110" {
		t.Fatalf("backend.cpu.implemented = %q, %v; want 110", got, err)
	}
	metalKeys := []string{
		"backend.metal.implemented",
		"backend.metal.defaults",
		"backend.metal.refusing_count",
		"backend.metal.refusing_list",
		"backend.metal.refusing_code_list",
		"backend.metal.defaults_list",
		"backend.metal.defaults_code_list",
		"backend.metal.relu_backward_status",
	}
	for _, key := range metalKeys {
		t.Run("absent metal value "+key, func(t *testing.T) {
			if got, err := caps.value(key); err == nil {
				t.Errorf("caps.value(%q) = %q, nil; want error when metal is absent", key, got)
			} else if !strings.Contains(err.Error(), `backend "metal"`) || !strings.Contains(err.Error(), key) {
				t.Errorf("caps.value(%q) err = %v; want error naming key and missing backend", key, err)
			}
			span := "<!--cap:" + key + "-->0<!--/cap-->"
			if _, _, err := applyCapsWith(span, caps, func(v string) string { return v }); err == nil {
				t.Errorf("applyCapsWith(%q) succeeded with metal absent; want error", span)
			}
		})
	}
	// Defense in depth: even if a capabilitiesData struct lacks cpu or wgpu,
	// value() must fail closed rather than rendering zero values.
	emptyCaps := &capabilitiesData{}
	for _, key := range []string{"backend.cpu.implemented", "backend.cpu.defaults", "backend.wgpu.implemented", "backend.wgpu.defaults"} {
		if got, err := emptyCaps.value(key); err == nil {
			t.Errorf("emptyCaps.value(%q) = %q, nil; want error", key, got)
		}
	}

	for _, req := range []string{"cpu", "wgpu"} {
		t.Run("missing "+req, func(t *testing.T) {
			if err := deleteImpl(t, noMetal, req); err == nil {
				t.Errorf("expected error when required backend %q is missing", req)
			}
		})
	}

	metalNoDefaults := strings.Replace(fixtureCaps,
		`"refusing_defaults": ["group_norm_backward"],
        "trait_defaults": ["autocast_region", "group_norm_backward"]`,
		`"refusing_defaults": ["group_norm_backward"]`, 1)
	if metalNoDefaults == fixtureCaps {
		t.Fatal("trait_defaults edit did not apply to fixtureCaps")
	}
	_, err = parseCapabilities([]byte(metalNoDefaults), "metal-no-defaults")
	if err == nil || !strings.Contains(err.Error(), `missing required key "trait_defaults" in "backends.implementations.metal"`) {
		t.Errorf("present metal entry without trait_defaults: err = %v, want missing-key error", err)
	}

	metalNoCrate := strings.Replace(fixtureCaps, `"crate": "ojas-metal"`, `"crate": ""`, 1)
	if _, err := parseCapabilities([]byte(metalNoCrate), "metal-no-crate"); err == nil {
		t.Errorf("expected error for a present metal entry with an empty crate")
	}

	// Numeric/implementation spans for a backend absent from implementations
	// must fail closed instead of silently rendering zero values.
	for _, key := range []string{
		"backend.metal.implemented",
		"backend.metal.defaults",
		"backend.metal.refusing_count",
		"backend.metal.refusing_list",
		"backend.metal.refusing_code_list",
		"backend.metal.defaults_list",
		"backend.metal.defaults_code_list",
		"backend.metal.relu_backward_status",
		"backend.cuda.implemented",
	} {
		if got, err := caps.value(key); err == nil {
			t.Errorf("no-metal caps.value(%q) = %q, nil; want fail-closed error", key, got)
		}
	}
}

func TestCapabilitiesExternalBackendsValidationAndSpan(t *testing.T) {
	const metalBlock = `      "metal": {
        "crate": "ojas-metal",
        "implemented": 118,
        "refusing_defaults": ["group_norm_backward"],
        "trait_defaults": ["autocast_region", "group_norm_backward"]
      },
`
	noMetal := strings.Replace(fixtureCaps, metalBlock, "", 1)
	withExtMetal := strings.Replace(noMetal, `"external": {},`, `"external": {
      "metal": {
        "crate": "ojas-metal",
        "repo": "github.com/bharathvbcr/tessl",
        "status_note": "external backend (ojas-metal in github.com/bharathvbcr/tessl); op coverage is maintained in the tessl repository"
      }
    },`, 1)

	caps, err := parseCapabilities([]byte(withExtMetal), "with-ext-metal")
	if err != nil {
		t.Fatalf("valid external metal backend failed to parse: %v", err)
	}
	got, err := caps.value("backend.metal.external_note")
	if err != nil {
		t.Fatalf("backend.metal.external_note: %v", err)
	}
	want := "external backend (ojas-metal in github.com/bharathvbcr/tessl); op coverage is maintained in the tessl repository"
	if got != want {
		t.Fatalf("backend.metal.external_note = %q, want %q", got, want)
	}
	if _, err := caps.value("backend.metal.implemented"); err == nil {
		t.Errorf("expected backend.metal.implemented to fail closed when metal is only in backends.external")
	}
	if got, err := caps.value("backend.wgpu.relu_backward_status"); err == nil {
		t.Errorf("backend.wgpu.relu_backward_status = %q; the sentence describes Metal only", got)
	}
	if _, err := caps.value("backend.cuda.external_note"); err == nil {
		t.Errorf("expected missing external backend key to fail closed")
	}

	// Missing backends.external object must fail.
	missingExt := strings.Replace(noMetal, `"external": {},`, "", 1)
	if _, err := parseCapabilities([]byte(missingExt), "missing-external"); err == nil || !strings.Contains(err.Error(), `missing required key "external"`) {
		t.Errorf("missing backends.external: err = %v, want missing-key error", err)
	}

	// External entry missing required key must fail.
	missingNote := strings.Replace(withExtMetal, `"status_note": "external backend (ojas-metal in github.com/bharathvbcr/tessl); op coverage is maintained in the tessl repository"`, "", 1)
	missingNote = strings.Replace(missingNote, `"repo": "github.com/bharathvbcr/tessl",`, `"repo": "github.com/bharathvbcr/tessl"`, 1)
	if _, err := parseCapabilities([]byte(missingNote), "missing-status-note"); err == nil || !strings.Contains(err.Error(), `missing required key "status_note" in "backends.external.metal"`) {
		t.Errorf("missing status_note: err = %v, want missing-key error", err)
	}

	// Empty field in external entry must fail.
	emptyRepo := strings.Replace(withExtMetal, `"repo": "github.com/bharathvbcr/tessl"`, `"repo": ""`, 1)
	if _, err := parseCapabilities([]byte(emptyRepo), "empty-repo"); err == nil {
		t.Errorf("expected error for external backend with empty repo")
	}

	// Overlap between implementations and external must fail.
	overlap := strings.Replace(fixtureCaps, `"external": {},`, `"external": {
      "metal": {
        "crate": "ojas-metal",
        "repo": "github.com/bharathvbcr/tessl",
        "status_note": "external"
      }
    },`, 1)
	if _, err := parseCapabilities([]byte(overlap), "overlap"); err == nil || !strings.Contains(err.Error(), "both backends.implementations and backends.external") {
		t.Errorf("overlap between implementations and external: err = %v, want overlap error", err)
	}
}

func TestRunRejectsStaleExtensionsTesslInHandbook(t *testing.T) {
	files := baseFiles()
	files["docs/handbook/getting-started.md"] = "# Getting started\n\n`extensions/tessl` lives in this monorepo.\n"
	scratchRepo(t, files)
	for _, check := range []bool{true, false} {
		err := run(check)
		if err == nil || !strings.Contains(err.Error(), "extensions/tessl") {
			t.Errorf("check=%v: err = %v, want error mentioning extensions/tessl", check, err)
		}
	}
}

// deleteImpl parses doc after removing the backends.implementations entry
// named bname, and returns parseCapabilities' error.
func deleteImpl(t *testing.T, doc, bname string) error {
	t.Helper()
	var root map[string]any
	if err := json.Unmarshal([]byte(doc), &root); err != nil {
		t.Fatal(err)
	}
	backends, _ := root["backends"].(map[string]any)
	impls, _ := backends["implementations"].(map[string]any)
	if _, ok := impls[bname]; !ok {
		t.Fatalf("fixture has no %q implementation to delete", bname)
	}
	delete(impls, bname)
	b, err := json.Marshal(root)
	if err != nil {
		t.Fatal(err)
	}
	_, err = parseCapabilities(b, "missing-"+bname)
	return err
}

func TestHandbookPagesAreCollected(t *testing.T) {
	files := baseFiles()
	files["docs/handbook/why-ojas.md"] = "# Why ojas\n\nPrinciples.\n"
	scratchRepo(t, files)
	// Write an untracked file under docs/handbook/ to confirm it is ignored.
	if err := os.WriteFile("docs/handbook/scratch.md", []byte("# Scratch\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	tracked, err := loadTracked()
	if err != nil {
		t.Fatal(err)
	}
	members, err := workspaceMembersFile("Cargo.toml")
	if err != nil {
		t.Fatal(err)
	}
	docs, err := collect(tracked, members)
	if err != nil {
		t.Fatal(err)
	}
	var handbookSlugs []string
	for _, d := range docs {
		if d.Cat == "handbook" {
			handbookSlugs = append(handbookSlugs, d.Slug)
		}
	}
	want := "handbook,handbook-limitations-and-known-issues,handbook-using-ojas,handbook-why-ojas"
	if strings.Join(handbookSlugs, ",") != want {
		t.Fatalf("handbook slugs = %q, want %q", strings.Join(handbookSlugs, ","), want)
	}
}

func TestUnmarkedCapsFlagsHardcodedBackendCounts(t *testing.T) {
	in := "Metal <!--cap:backend.metal.implemented-->118<!--/cap--> of the <!--cap:backend.total-->123<!--/cap--> Backend methods.\nStale: 101 of the 107 Backend methods.\nCPU overrides 97 of 107\n"
	got := unmarkedCaps(in)
	want := []string{`line 2: "101 of the 107 Backend methods"`, `line 3: "CPU overrides 97 of 107"`}
	if strings.Join(got, "|") != strings.Join(want, "|") {
		t.Fatalf("got %q, want %q", got, want)
	}
	if hits := unmarkedCaps("Metal <!--cap:backend.metal.implemented-->118<!--/cap--> of <!--cap:backend.total-->123<!--/cap--> Backend methods"); len(hits) != 0 {
		t.Fatalf("marked counts flagged: %q", hits)
	}
}

func TestSkipLinkContrastRatioCalculation(t *testing.T) {
	cases := []struct {
		name    string
		fg, bg  string
		wantMin float64
		wantMax float64
	}{
		{"accent fill token (#ffffff on #e11d48)", "#ffffff", "#e11d48", 4.69, 4.71},
		{"accent fill hover token (#ffffff on #be123c)", "#ffffff", "#be123c", 6.28, 6.30},
		{"legacy hardcoded #ff2d55 (#fff on #ff2d55)", "#fff", "#ff2d55", 3.64, 3.66},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			fg, err := parseHexColor(tc.fg)
			if err != nil {
				t.Fatalf("parseHexColor(%q): %v", tc.fg, err)
			}
			bg, err := parseHexColor(tc.bg)
			if err != nil {
				t.Fatalf("parseHexColor(%q): %v", tc.bg, err)
			}
			got := contrastRatio(fg, bg)
			if got < tc.wantMin || got > tc.wantMax {
				t.Fatalf("contrastRatio(%s, %s) = %.4f, want in [%.2f, %.2f]", tc.fg, tc.bg, got, tc.wantMin, tc.wantMax)
			}
		})
	}
}

func TestCheckSiteCSSContrast(t *testing.T) {
	validCSS := `:root {
  --ojas-accent-fill: #e11d48;
  --ojas-accent-fill-hover: #be123c;
  --ojas-accent-ink: #ffffff;
}
.skip-link {
  background-color: var(--ojas-accent-fill);
  color: var(--ojas-accent-ink);
}
.skip-link:hover {
  background-color: var(--ojas-accent-fill-hover);
}
.skip-link:focus {
  transform: translateY(0.75rem);
  outline: 2px solid #fff;
  outline-offset: 2px;
}
`
	if err := checkSiteCSSContrast(validCSS, "valid.css"); err != nil {
		t.Fatalf("valid token pair rejected: %v", err)
	}

	failCases := []struct {
		name    string
		css     string
		wantSub string
	}{
		{
			name: "hardcoded #ff2d55 background",
			css: `:root {
  --ojas-accent-fill: #e11d48;
  --ojas-accent-ink: #ffffff;
}
.skip-link {
  background: #ff2d55;
  color: var(--ojas-accent-ink);
}`,
			wantSub: "var(--...)",
		},
		{
			name: "hardcoded #fff text color even with passing contrast",
			css: `:root {
  --ojas-accent-fill: #e11d48;
}
.skip-link {
  background-color: var(--ojas-accent-fill);
  color: #fff;
}`,
			wantSub: "var(--...)",
		},
		{
			name: "lightened accent fill token (#ff2d55 at 3.65:1)",
			css: `:root {
  --ojas-accent-fill: #ff2d55;
  --ojas-accent-ink: #ffffff;
}
.skip-link {
  background-color: var(--ojas-accent-fill);
  color: var(--ojas-accent-ink);
}`,
			wantSub: "3.65:1",
		},
		{
			name: "lightened accent fill token (#f43f5e below 4.5:1)",
			css: `:root {
  --ojas-accent-fill: #f43f5e;
  --ojas-accent-ink: #ffffff;
}
.skip-link {
  background-color: var(--ojas-accent-fill);
  color: var(--ojas-accent-ink);
}`,
			wantSub: "below WCAG AA 4.50:1",
		},
		{
			name: "lightened hover token regression",
			css: `:root {
  --ojas-accent-fill: #e11d48;
  --ojas-accent-fill-hover: #fb7185;
  --ojas-accent-ink: #ffffff;
}
.skip-link {
  background-color: var(--ojas-accent-fill);
  color: var(--ojas-accent-ink);
}
.skip-link:hover {
  background-color: var(--ojas-accent-fill-hover);
}`,
			wantSub: ".skip-link:hover",
		},
		{
			name: "undefined token reference",
			css: `:root {
  --ojas-accent-ink: #ffffff;
}
.skip-link {
  background-color: var(--ojas-accent-fill);
  color: var(--ojas-accent-ink);
}`,
			wantSub: "undefined :root token --ojas-accent-fill",
		},
		{
			name:    "missing .skip-link rule",
			css:     `:root { --ojas-accent-fill: #e11d48; --ojas-accent-ink: #ffffff; }`,
			wantSub: "missing .skip-link rule",
		},
	}

	for _, tc := range failCases {
		t.Run(tc.name, func(t *testing.T) {
			err := checkSiteCSSContrast(tc.css, "test.css")
			if err == nil {
				t.Fatalf("expected error containing %q, got nil", tc.wantSub)
			}
			if !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("error = %q, want substring %q", err.Error(), tc.wantSub)
			}
		})
	}
}

func TestRunEnforcesSkipLinkContrast(t *testing.T) {
	badCases := map[string]string{
		"hardcoded #ff2d55": `:root {
  --ojas-accent-fill: #e11d48;
  --ojas-accent-ink: #ffffff;
}
.skip-link {
  background: #ff2d55;
  color: #fff;
}
`,
		"lightened token #ff2d55": `:root {
  --ojas-accent-fill: #ff2d55;
  --ojas-accent-ink: #ffffff;
}
.skip-link {
  background-color: var(--ojas-accent-fill);
  color: var(--ojas-accent-ink);
}
`,
	}
	for name, css := range badCases {
		t.Run(name, func(t *testing.T) {
			files := baseFiles()
			files["site/assets/ojas.css"] = css
			scratchRepo(t, files)
			for _, check := range []bool{true, false} {
				if err := run(check); err == nil {
					t.Errorf("check=%v: expected error for %s, got nil", check, name)
				}
			}
		})
	}

	// Confirm the valid token pair passes both run(false) and run(true).
	scratchRepo(t, baseFiles())
	if err := run(false); err != nil {
		t.Fatalf("valid CSS failed run(false): %v", err)
	}
	if err := run(true); err != nil {
		t.Fatalf("valid CSS failed run(true): %v", err)
	}
}

func wcagContrastRatio(t *testing.T, hexA, hexB string) float64 {
	t.Helper()
	a, err := parseHexColor(hexA)
	if err != nil {
		t.Fatalf("%s: %v", hexA, err)
	}
	b, err := parseHexColor(hexB)
	if err != nil {
		t.Fatalf("%s: %v", hexB, err)
	}
	return contrastRatio(a, b)
}

func readSiteAsset(t *testing.T, rel string) string {
	t.Helper()
	for _, path := range []string{rel, filepath.Join("..", "..", rel)} {
		b, err := os.ReadFile(path)
		if err == nil {
			return string(b)
		}
	}
	t.Fatalf("could not read %s", rel)
	return ""
}

func TestMermaidDiagramContrastTokens(t *testing.T) {
	css := readSiteAsset(t, "site/assets/ojas.css")
	reVar := regexp.MustCompile(`(--ojas-diagram-[a-z-]+)\s*:\s*(#[0-9a-fA-F]{6})\s*;`)
	tokens := map[string]string{}
	for _, m := range reVar.FindAllStringSubmatch(css, -1) {
		tokens[m[1]] = strings.ToLower(m[2])
	}

	requiredTokens := []string{
		"--ojas-diagram-canvas",
		"--ojas-diagram-edge-bg",
		"--ojas-diagram-edge-text",
		"--ojas-diagram-cluster-bg",
		"--ojas-diagram-cluster-border",
		"--ojas-diagram-note-bg",
		"--ojas-diagram-note-border",
	}
	for _, name := range requiredTokens {
		if _, ok := tokens[name]; !ok {
			t.Fatalf("site/assets/ojas.css missing required diagram token %s", name)
		}
	}

	canvas := tokens["--ojas-diagram-canvas"]
	edgeBg := tokens["--ojas-diagram-edge-bg"]
	edgeText := tokens["--ojas-diagram-edge-text"]
	clusterBg := tokens["--ojas-diagram-cluster-bg"]
	clusterBorder := tokens["--ojas-diagram-cluster-border"]
	noteBg := tokens["--ojas-diagram-note-bg"]
	noteBorder := tokens["--ojas-diagram-note-border"]

	// WCAG 2.2 SC 1.4.11 Non-text Contrast (Level AA, G209): >= 3:1 on both sides of borders.
	borderChecks := []struct {
		name string
		a, b string
	}{
		{"cluster border vs canvas", clusterBorder, canvas},
		{"cluster border vs cluster bg", clusterBorder, clusterBg},
		{"note border vs canvas", noteBorder, canvas},
		{"note border vs note bg", noteBorder, noteBg},
	}
	for _, tc := range borderChecks {
		if ratio := wcagContrastRatio(t, tc.a, tc.b); ratio < 3.0 {
			t.Errorf("%s (%s vs %s): contrast %.2f:1 < 3.0:1", tc.name, tc.a, tc.b, ratio)
		}
	}

	// WCAG 2.2 SC 1.4.3 Contrast (Minimum): >= 4.5:1 for text labels.
	textChecks := []struct {
		name string
		a, b string
	}{
		{"diagram text vs canvas", edgeText, canvas},
		{"diagram text vs edge bg", edgeText, edgeBg},
		{"diagram text vs cluster bg", edgeText, clusterBg},
		{"diagram text vs note bg", edgeText, noteBg},
	}
	for _, tc := range textChecks {
		if ratio := wcagContrastRatio(t, tc.a, tc.b); ratio < 4.5 {
			t.Errorf("%s (%s vs %s): contrast %.2f:1 < 4.5:1", tc.name, tc.a, tc.b, ratio)
		}
	}

	refCSS := readSiteAsset(t, "site/assets/reference.css")
	if !strings.Contains(refCSS, "var(--ojas-diagram-canvas, #0d0d11)") {
		t.Errorf("site/assets/reference.css missing var(--ojas-diagram-canvas, #0d0d11) for figure.diagram")
	}

	refJS := readSiteAsset(t, "site/assets/reference.js")
	for _, want := range []string{
		"--ojas-diagram-cluster-bg",
		"--ojas-diagram-cluster-border",
		"--ojas-diagram-note-bg",
		"--ojas-diagram-note-border",
		"clusterBkg:",
		"clusterBorder:",
		"noteBkgColor:",
		"noteBorderColor:",
		"noteTextColor:",
		".cluster rect",
		"rect.note",
	} {
		if !strings.Contains(refJS, want) {
			t.Errorf("site/assets/reference.js missing %q", want)
		}
	}
}

func TestAnnouncementBannerContrast(t *testing.T) {
	indexHTML := readSiteAsset(t, "site/index.html")

	// Parse the inline Tailwind brand palette from site/index.html.
	reBrandBlock := regexp.MustCompile(`(?s)\bbrand\s*:\s*\{([^}]*)\}`)
	brandBlock := reBrandBlock.FindStringSubmatch(indexHTML)
	if len(brandBlock) < 2 {
		t.Fatalf("site/index.html missing inline Tailwind brand palette")
	}
	brandPalette := map[string]string{}
	rePaletteEntry := regexp.MustCompile(`([a-zA-Z0-9]+)\s*:\s*'(#[0-9a-fA-F]{6})'`)
	for _, m := range rePaletteEntry.FindAllStringSubmatch(brandBlock[1], -1) {
		brandPalette[m[1]] = strings.ToLower(m[2])
	}

	// Standard Tailwind v3 colors used in #announcement.
	tailwindColors := map[string]string{
		"black":     "#000000",
		"white":     "#ffffff",
		"slate-50":  "#f8fafc",
		"slate-100": "#f1f5f9",
		"slate-200": "#e2e8f0",
		"slate-300": "#cbd5e1",
		"slate-400": "#94a3b8",
		"slate-500": "#64748b",
		"slate-600": "#475569",
		"slate-700": "#334155",
		"slate-800": "#1e293b",
		"slate-900": "#0f172a",
		"slate-950": "#020617",
	}

	resolveColor := func(token string) (rgbColor, float64) {
		t.Helper()
		alpha := 1.0
		name := token
		if base, pct, ok := strings.Cut(token, "/"); ok {
			n, err := strconv.ParseFloat(pct, 64)
			if err != nil {
				t.Fatalf("invalid opacity modifier in %q: %v", token, err)
			}
			alpha = n / 100.0
			name = base
		}
		var hex string
		if shade, ok := strings.CutPrefix(name, "brand-"); ok {
			hex = brandPalette[shade]
		} else {
			hex = tailwindColors[name]
		}
		if hex == "" {
			t.Fatalf("could not resolve Tailwind color token %q", token)
		}
		c, err := parseHexColor(hex)
		if err != nil {
			t.Fatalf("parseHexColor(%q) for %q: %v", hex, token, err)
		}
		return c, alpha
	}

	compositeOver := func(fg rgbColor, alpha float64, bg rgbColor) rgbColor {
		return rgbColor{
			r: uint8(math.Round(float64(fg.r)*alpha + float64(bg.r)*(1-alpha))),
			g: uint8(math.Round(float64(fg.g)*alpha + float64(bg.g)*(1-alpha))),
			b: uint8(math.Round(float64(fg.b)*alpha + float64(bg.b)*(1-alpha))),
		}
	}

	findClassWithPrefix := func(classes []string, prefix string) string {
		for _, cls := range classes {
			if strings.HasPrefix(cls, prefix) {
				val := strings.TrimPrefix(cls, prefix)
				if strings.HasPrefix(val, "brand-") || strings.HasPrefix(val, "slate-") ||
					val == "black" || val == "white" ||
					strings.HasPrefix(val, "white/") || strings.HasPrefix(val, "black/") {
					return val
				}
			}
		}
		return ""
	}

	// Extract the #announcement opening tag and its inner block.
	reAnnounce := regexp.MustCompile(`(?s)<div\s+id="announcement"\s+class="([^"]+)"[^>]*>(.*?)</div>\s*</div>`)
	annMatch := reAnnounce.FindStringSubmatch(indexHTML)
	if len(annMatch) < 3 {
		t.Fatalf("site/index.html missing #announcement banner")
	}
	bannerClasses := strings.Fields(annMatch[1])
	bannerBody := annMatch[2]

	type stopSpec struct {
		name  string
		token string
		color rgbColor
	}
	var stops []stopSpec
	for _, prefix := range []string{"from-", "via-", "to-"} {
		tok := findClassWithPrefix(bannerClasses, prefix)
		if tok == "" {
			t.Fatalf("#announcement missing %s* gradient stop class in %q", prefix, annMatch[1])
		}
		c, a := resolveColor(tok)
		if a != 1.0 {
			t.Fatalf("#announcement gradient stop %s%s expected opaque color", prefix, tok)
		}
		stops = append(stops, stopSpec{name: prefix + tok, token: tok, color: c})
	}

	// Extract Verified badge, banner copy, and #dismissAnnounce button.
	reVerified := regexp.MustCompile(`(?s)<span\s+class="([^"]+)"[^>]*>\s*Verified\s*</span>`)
	verifiedMatch := reVerified.FindStringSubmatch(bannerBody)
	if len(verifiedMatch) < 2 {
		t.Fatalf("#announcement missing Verified badge span")
	}
	verifiedClasses := strings.Fields(verifiedMatch[1])
	verifiedTextTok := findClassWithPrefix(verifiedClasses, "text-")
	verifiedBgTok := findClassWithPrefix(verifiedClasses, "bg-")
	if verifiedTextTok == "" {
		t.Fatalf("Verified badge missing text-* class in %q", verifiedMatch[1])
	}

	reCopy := regexp.MustCompile(`(?s)<span\s+class="([^"]+)"[^>]*>\s*<strong>`)
	copyMatch := reCopy.FindStringSubmatch(bannerBody)
	if len(copyMatch) < 2 {
		t.Fatalf("#announcement missing banner copy span")
	}
	copyTextTok := findClassWithPrefix(strings.Fields(copyMatch[1]), "text-")
	if copyTextTok == "" {
		t.Fatalf("banner copy missing text-* class in %q", copyMatch[1])
	}

	reDismiss := regexp.MustCompile(`(?s)<button\b[^>]*id="dismissAnnounce"[^>]*class="([^"]+)"`)
	dismissMatch := reDismiss.FindStringSubmatch(bannerBody)
	if len(dismissMatch) < 2 {
		t.Fatalf("#announcement missing #dismissAnnounce button")
	}
	dismissClasses := strings.Fields(dismissMatch[1])
	dismissTextTok := findClassWithPrefix(dismissClasses, "text-")
	dismissHoverTextTok := findClassWithPrefix(dismissClasses, "hover:text-")
	dismissHoverBgTok := findClassWithPrefix(dismissClasses, "hover:bg-")
	if dismissTextTok == "" {
		t.Fatalf("#dismissAnnounce missing text-* class in %q", dismissMatch[1])
	}

	type textElement struct {
		name    string
		fgToken string
		bgToken string
	}
	elements := []textElement{
		{name: "Verified badge", fgToken: verifiedTextTok, bgToken: verifiedBgTok},
		{name: "banner copy", fgToken: copyTextTok},
		{name: "#dismissAnnounce", fgToken: dismissTextTok},
	}
	if dismissHoverTextTok != "" {
		elements = append(elements, textElement{
			name:    "#dismissAnnounce:hover",
			fgToken: dismissHoverTextTok,
			bgToken: dismissHoverBgTok,
		})
	}

	// WCAG 2.2 SC 1.4.3 Contrast (Minimum) (Level AA): >= 4.5:1 across every banner gradient stop.
	for _, el := range elements {
		fg, fgAlpha := resolveColor(el.fgToken)
		for _, stop := range stops {
			bg := stop.color
			if el.bgToken != "" {
				fill, fillAlpha := resolveColor(el.bgToken)
				bg = compositeOver(fill, fillAlpha, bg)
			}
			effFg := compositeOver(fg, fgAlpha, bg)
			if ratio := contrastRatio(effFg, bg); ratio < 4.5 {
				bgDesc := stop.name
				if el.bgToken != "" {
					bgDesc = fmt.Sprintf("%s over %s", el.bgToken, stop.name)
				}
				t.Errorf("%s (%s on %s): contrast %.2f:1 < 4.5:1",
					el.name, el.fgToken, bgDesc, ratio)
			}
		}
	}
}

var (
	interactiveTagRe = regexp.MustCompile(`(?is)<(button|a)\b[^>]*>`)
	classAttrRe      = regexp.MustCompile(`(?is)\bclass\s*=\s*(?:"([^"]*)"|'([^']*)')`)
	cssRuleRe        = func(sel string) *regexp.Regexp {
		return regexp.MustCompile(`(?s)` + regexp.QuoteMeta(sel) + `\s*\{([^}]*)\}`)
	}
)

var forbiddenLowOpacityBorderClasses = []string{
	"border-white/10",
	"border-brand-500/30",
	"border-brand-500/40",
}

// checkInteractiveBorderContrast enforces WCAG 2.2 SC 1.4.11 non-text contrast
// guardrails statically across site/index.html, site/assets/ojas.css, and
// site/assets/reference.css.
func checkInteractiveBorderContrast(indexHTML, ojasCSS, refCSS string) []string {
	var errs []string

	// 1. Verify semantic border custom properties in ojas.css.
	for _, token := range []string{
		"--control-border: #64748b",
		"--control-border-hover: #94a3b8",
		"--control-border-brand: #f43f5e",
		"--control-border-brand-hover: #fb7185",
		"--control-border-active: var(--control-border-brand)",
	} {
		if !strings.Contains(ojasCSS, token) {
			errs = append(errs, fmt.Sprintf("site/assets/ojas.css missing semantic token %q", token))
		}
	}

	// 2. Verify structural base selectors in ojas.css.
	for _, sel := range []string{
		`a.glass-card`,
		`nav[aria-label="Guide"] a`,
		`#guide .glass-card a`,
		`footer nav[aria-label="Related projects"] a`,
		`#cmdModal button[onclick]`,
		`#bOversize`,
		`.p-act[data-act="panic"]`,
		`header a[href="#doc-quickstart"]`,
		`nav[aria-label="Guide"] a[href="reference/"]`,
		`a.glass-card[href="#roadmap"]`,
	} {
		if !strings.Contains(ojasCSS, sel) {
			errs = append(errs, fmt.Sprintf("site/assets/ojas.css missing structural selector %q", sel))
		}
	}

	// 3. Verify reference.css .ref-card and .prose-ojas .copy rules use var(--control-border).
	for _, sel := range []string{".ref-card", ".prose-ojas .copy"} {
		m := cssRuleRe(sel).FindStringSubmatch(refCSS)
		if m == nil {
			errs = append(errs, fmt.Sprintf("site/assets/reference.css missing rule for %s", sel))
			continue
		}
		body := m[1]
		if !strings.Contains(body, "var(--control-border)") {
			errs = append(errs, fmt.Sprintf("site/assets/reference.css %s rule must use var(--control-border)", sel))
		}
		if strings.Contains(body, "rgba(255,255,255,.1)") || strings.Contains(body, "rgba(255, 255, 255, 0.1)") {
			errs = append(errs, fmt.Sprintf("site/assets/reference.css %s rule uses low-opacity border", sel))
		}
	}

	// 4. Reject low-opacity Tailwind border utilities on <button> and <a> elements in index.html.
	for _, loc := range interactiveTagRe.FindAllStringIndex(indexHTML, -1) {
		tag := indexHTML[loc[0]:loc[1]]
		cm := classAttrRe.FindStringSubmatch(tag)
		if cm == nil {
			continue
		}
		clsStr := cm[1]
		if clsStr == "" {
			clsStr = cm[2]
		}
		line := 1 + strings.Count(indexHTML[:loc[0]], "\n")
		for _, tok := range strings.Fields(clsStr) {
			for _, bad := range forbiddenLowOpacityBorderClasses {
				if tok == bad {
					errs = append(errs, fmt.Sprintf("site/index.html:%d interactive element uses low-opacity border utility %q", line, tok))
				}
			}
		}
	}

	return errs
}

func TestNonTextContrastGuardrail(t *testing.T) {
	t.Chdir("../..")
	indexHTML, err := os.ReadFile("site/index.html")
	if err != nil {
		t.Fatal(err)
	}
	ojasCSS, err := os.ReadFile("site/assets/ojas.css")
	if err != nil {
		t.Fatal(err)
	}
	refCSS, err := os.ReadFile("site/assets/reference.css")
	if err != nil {
		t.Fatal(err)
	}
	if errs := checkInteractiveBorderContrast(string(indexHTML), string(ojasCSS), string(refCSS)); len(errs) > 0 {
		t.Fatalf("non-text contrast guardrail violations:\n  %s", strings.Join(errs, "\n  "))
	}
}

func TestNonTextContrastGuardrailRejectsLowOpacityBorders(t *testing.T) {
	t.Chdir("../..")
	ojasCSS, err := os.ReadFile("site/assets/ojas.css")
	if err != nil {
		t.Fatal(err)
	}
	refCSS, err := os.ReadFile("site/assets/reference.css")
	if err != nil {
		t.Fatal(err)
	}

	cases := map[string]struct {
		html    string
		ref     string
		wantSub string
	}{
		"button with border-white/10": {
			html:    `<button type="button" class="px-3 py-1 rounded border border-white/10">Run</button>`,
			ref:     string(refCSS),
			wantSub: "border-white/10",
		},
		"button with border-brand-500/40": {
			html:    `<button type="button" class="px-3 py-1 rounded border border-brand-500/40">Panic</button>`,
			ref:     string(refCSS),
			wantSub: "border-brand-500/40",
		},
		"card link with border-brand-500/30": {
			html:    `<a href="#roadmap" class="glass-card rounded-2xl border border-brand-500/30">Roadmap</a>`,
			ref:     string(refCSS),
			wantSub: "border-brand-500/30",
		},
		"ref-card with translucent border": {
			html:    `<a href="#ok" class="glass-card">OK</a>`,
			ref:     strings.Replace(string(refCSS), ".ref-card { display: block; height: 100%; padding: 1rem; border: 1px solid var(--control-border);", ".ref-card { display: block; height: 100%; padding: 1rem; border: 1px solid rgba(255,255,255,.1);", 1),
			wantSub: ".ref-card",
		},
		"copy button without semantic border": {
			html:    `<a href="#ok" class="glass-card">OK</a>`,
			ref:     strings.Replace(string(refCSS), "padding: .25rem .6rem; border: 1px solid var(--control-border);", "padding: .25rem .6rem;", 1),
			wantSub: ".prose-ojas .copy",
		},
	}

	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			errs := checkInteractiveBorderContrast(tc.html, string(ojasCSS), tc.ref)
			if len(errs) == 0 {
				t.Fatalf("expected guardrail failure containing %q, got none", tc.wantSub)
			}
			joined := strings.Join(errs, "\n")
			if !strings.Contains(joined, tc.wantSub) {
				t.Fatalf("expected error mentioning %q, got:\n%s", tc.wantSub, joined)
			}
		})
	}
}

func TestUpdateViewActiveCellsUseWhiteText(t *testing.T) {
	t.Chdir("../..")
	raw, err := os.ReadFile("site/index.html")
	if err != nil {
		t.Fatal(err)
	}
	html := string(raw)
	start := strings.Index(html, "function updateView()")
	if start == -1 {
		t.Fatal("site/index.html missing function updateView()")
	}
	body := html[start:]
	end := strings.Index(body, "$('vGrid').innerHTML")
	if end == -1 {
		t.Fatal("updateView() missing $('vGrid').innerHTML assignment")
	}
	body = body[:end]

	if !strings.Contains(body, "'bg-brand-500/70 border-brand-400 text-white'") {
		t.Errorf("updateView() must pair active bg-brand-500/70 cells with text-white:\n%s", body)
	}
	if !strings.Contains(body, "'bg-brand-900/60 border-brand-500/60 text-slate-300'") {
		t.Errorf("updateView() must keep out-of-range bg-brand-900/60 cells with text-slate-300:\n%s", body)
	}
	if !strings.Contains(body, "'bg-white/5 border-white/10 text-slate-300'") {
		t.Errorf("updateView() must keep inactive bg-white/5 cells with text-slate-300:\n%s", body)
	}
	cellIdx := strings.Index(body, "view-cell")
	if cellIdx == -1 {
		t.Fatalf("updateView() missing view-cell template:\n%s", body)
	}
	cellLine := body[cellIdx:]
	if nl := strings.IndexByte(cellLine, '\n'); nl != -1 {
		cellLine = cellLine[:nl]
	}
	if strings.Contains(cellLine, "text-slate-300") {
		t.Errorf("updateView() view-cell template must not apply text-slate-300 unconditionally:\n%s", cellLine)
	}
}

func TestReferenceCSSCopyButtonTargetSize(t *testing.T) {
	cssPath := "site/assets/reference.css"
	raw, err := os.ReadFile(cssPath)
	if err != nil {
		raw, err = os.ReadFile(filepath.Join("..", "..", cssPath))
	}
	if err != nil {
		t.Fatalf("read %s: %v", cssPath, err)
	}
	css := string(raw)

	findRule := func(selector string) string {
		t.Helper()
		prefix := selector + " {"
		for _, line := range strings.Split(css, "\n") {
			trimmed := strings.TrimSpace(line)
			if strings.HasPrefix(trimmed, prefix) {
				return trimmed
			}
		}
		t.Fatalf("missing CSS rule for %q in %s", selector, cssPath)
		return ""
	}

	codeRule := findRule(".prose-ojas .code")
	for _, want := range []string{"display: grid", "grid-template-columns: minmax(0, 1fr) auto"} {
		if !strings.Contains(codeRule, want) {
			t.Errorf(".prose-ojas .code missing %q: %s", want, codeRule)
		}
	}

	copyRule := findRule(".prose-ojas .copy")
	for _, want := range []string{"min-width: 24px", "min-height: 24px", "grid-column: 2", "grid-row: 1"} {
		if !strings.Contains(copyRule, want) {
			t.Errorf(".prose-ojas .copy missing %q: %s", want, copyRule)
		}
	}
	if strings.Contains(copyRule, "position: absolute") {
		t.Errorf(".prose-ojas .copy must not use position: absolute (overlaps <pre>): %s", copyRule)
	}

	langRule := findRule(".prose-ojas .code-lang")
	for _, want := range []string{"grid-column: 1", "grid-row: 1"} {
		if !strings.Contains(langRule, want) {
			t.Errorf(".prose-ojas .code-lang missing %q: %s", want, langRule)
		}
	}
	if strings.Contains(langRule, "position: absolute") {
		t.Errorf(".prose-ojas .code-lang must not use position: absolute: %s", langRule)
	}
	if strings.Contains(css, ".prose-ojas .code-lang ~ pre") {
		t.Errorf("obsolete .prose-ojas .code-lang ~ pre padding workaround still present")
	}

	preRule := findRule(".prose-ojas .code pre")
	for _, want := range []string{"grid-column: 1 / -1", "grid-row: 2", "min-width: 0", "border-radius: 0 0 .75rem .75rem"} {
		if !strings.Contains(preRule, want) {
			t.Errorf(".prose-ojas .code pre missing %q: %s", want, preRule)
		}
	}
}

func TestReferenceCSSProseOverflowWrap(t *testing.T) {
	cssPath := "site/assets/reference.css"
	raw, err := os.ReadFile(cssPath)
	if err != nil {
		raw, err = os.ReadFile(filepath.Join("..", "..", cssPath))
	}
	if err != nil {
		t.Fatalf("read %s: %v", cssPath, err)
	}
	css := string(raw)

	findRule := func(selector string) string {
		t.Helper()
		prefix := selector + " {"
		for _, line := range strings.Split(css, "\n") {
			trimmed := strings.TrimSpace(line)
			if strings.HasPrefix(trimmed, prefix) {
				return trimmed
			}
		}
		t.Fatalf("missing CSS rule for %q in %s", selector, cssPath)
		return ""
	}

	proseRule := findRule(".prose-ojas")
	if !strings.Contains(proseRule, "overflow-wrap: break-word") {
		t.Errorf(".prose-ojas missing overflow-wrap: break-word: %s", proseRule)
	}

	inlineCodeRule := findRule(".prose-ojas code")
	if !strings.Contains(inlineCodeRule, "overflow-wrap: anywhere") {
		t.Errorf(".prose-ojas code missing overflow-wrap: anywhere: %s", inlineCodeRule)
	}

	preCodeRule := findRule(".prose-ojas pre code")
	for _, want := range []string{"overflow-wrap: normal", "white-space: pre"} {
		if !strings.Contains(preCodeRule, want) {
			t.Errorf(".prose-ojas pre code missing %q: %s", want, preCodeRule)
		}
	}
}

func TestBlocksSingleAndExtraH1(t *testing.T) {
	t.Run("single H1 with fenced comment", func(t *testing.T) {
		md := "# Page Title\n\nIntro paragraph.\n\n```sh\n# not a heading\n```\n\n## First Section\n"
		r := newRenderer("docs/example.md")
		out := r.blocks(splitLines(md))
		if r.title != "Page Title" {
			t.Fatalf("title = %q, want %q", r.title, "Page Title")
		}
		if r.extraH1s != 0 {
			t.Fatalf("extraH1s = %d, want 0", r.extraH1s)
		}
		if got := strings.Count(out, "<h1 "); got != 1 {
			t.Fatalf("<h1> count = %d, want 1\n%s", got, out)
		}
		if len(r.heads) != 1 || r.heads[0].Level != 2 || r.heads[0].Text != "First Section" {
			t.Fatalf("heads = %+v, want single H2 First Section", r.heads)
		}
	})

	t.Run("second H1 increments extraH1s and demotes to H2", func(t *testing.T) {
		md := "# Page Title\n\n# Second Round\n\n### Child\n"
		r := newRenderer("docs/example.md")
		out := r.blocks(splitLines(md))
		if r.title != "Page Title" {
			t.Fatalf("title = %q, want %q", r.title, "Page Title")
		}
		if r.extraH1s != 1 {
			t.Fatalf("extraH1s = %d, want 1", r.extraH1s)
		}
		if got := strings.Count(out, "<h1 "); got != 1 {
			t.Fatalf("<h1> count = %d, want 1\n%s", got, out)
		}
		if !strings.Contains(out, `<h2 id="second-round">Second Round `) {
			t.Fatalf("expected demoted <h2> for second H1, got:\n%s", out)
		}
		if len(r.heads) != 2 || r.heads[0].Level != 2 || r.heads[0].Text != "Second Round" || r.heads[1].Level != 3 || r.heads[1].Text != "Child" {
			t.Fatalf("heads = %+v, want [H2 Second Round, H3 Child]", r.heads)
		}
	})
}

func TestRunRejectsMultipleH1Headings(t *testing.T) {
	files := baseFiles()
	files["README.md"] += "\n# Second Top-Level Heading\n\nBody.\n"
	scratchRepo(t, files)
	for _, check := range []bool{true, false} {
		err := run(check)
		if err == nil || !strings.Contains(err.Error(), "extra H1") {
			t.Errorf("check=%v: got %v, want error mentioning extra H1", check, err)
		}
	}

	// Confirm a single H1 (even with # comments in code fences) passes both generate and -check.
	files = baseFiles()
	files["README.md"] += "\n## Valid Section\n\n```sh\n# shell comment\n```\n"
	scratchRepo(t, files)
	if err := run(false); err != nil {
		t.Fatalf("single H1 markdown failed run(false): %v", err)
	}
	if err := run(true); err != nil {
		t.Fatalf("single H1 markdown failed run(true): %v", err)
	}
}

func TestTopBarA11yAndFooterScriptOrder(t *testing.T) {
	bar := topBar()
	if !strings.Contains(bar, `<img src="../assets/ojas-tile-512.png" alt=""`) {
		t.Errorf("topBar() brand logo must use decorative alt=\"\":\n%s", bar)
	}
	if !strings.Contains(bar, `id="mobileNav" class="sm:hidden hidden border-t border-white/10" aria-label="Mobile site"`) {
		t.Errorf("topBar() #mobileNav must use aria-label=\"Mobile site\":\n%s", bar)
	}
	if violations := checkHTMLA11y("topBar", bar); len(violations) > 0 {
		t.Errorf("topBar() failed static a11y check: %v", violations)
	}

	sharedIdx := strings.Index(footer, `<script src="../assets/overflow-a11y.js"></script>`)
	refIdx := strings.Index(footer, `<script src="../assets/reference.js"></script>`)
	if sharedIdx == -1 || refIdx == -1 || sharedIdx >= refIdx {
		t.Errorf("footer must load overflow-a11y.js before reference.js:\n%s", footer)
	}
}

func TestTableEmptyHeaderCellsEmitTD(t *testing.T) {
	r := newRenderer("docs/page.md")
	out := r.table([]string{
		"| | Name |   | Right |",
		"|---|---|---|---:|",
		"| 1 | alpha | x | 42 |",
	})
	wantHead := `<thead><tr><td></td><th>Name</th><td></td><th style="text-align:right">Right</th></tr></thead>`
	if !strings.Contains(out, wantHead) {
		t.Errorf("unexpected table header:\n got  %s\n want substring %s", out, wantHead)
	}
	if violations := checkHTMLA11y("table", out); len(violations) > 0 {
		t.Errorf("rendered table failed static a11y check: %v", violations)
	}
}

func TestCheckHTMLA11yRejectsViolations(t *testing.T) {
	cases := []struct {
		name    string
		html    string
		wantSub string
	}{
		{
			name:    "empty th cell",
			html:    "<table><thead><tr><th></th><th>Col</th></tr></thead></table>",
			wantSub: "empty <th>",
		},
		{
			name:    "whitespace-only th cell",
			html:    "<table><thead><tr><th> \n\t </th><th>Col</th></tr></thead></table>",
			wantSub: "empty <th>",
		},
		{
			name:    "skipped heading h1 to h3",
			html:    "<h1>Title</h1><h3>Sub</h3>",
			wantSub: "skipped heading level <h3",
		},
		{
			name:    "skipped heading h2 to h4",
			html:    "<h1>Title</h1><h2>Sec</h2><h4>Deep</h4>",
			wantSub: "skipped heading level <h4",
		},
		{
			name:    "duplicate nav aria-label",
			html:    `<nav aria-label="Site"></nav><nav aria-label="site"></nav>`,
			wantSub: "duplicate <nav> aria-label",
		},
		{
			name:    "duplicate unlabeled nav",
			html:    `<nav></nav><nav></nav>`,
			wantSub: "duplicate unlabeled <nav>",
		},
		{
			name:    "redundant brand alt inside link",
			html:    `<a href="../"><img src="logo.png" alt="ojas"><span>ojas</span></a>`,
			wantSub: "redundant <img alt=",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			violations := checkHTMLA11y("test.html", tc.html)
			if len(violations) == 0 {
				t.Fatalf("expected violation containing %q, got none", tc.wantSub)
			}
			joined := strings.Join(violations, "; ")
			if !strings.Contains(joined, tc.wantSub) {
				t.Fatalf("got violations %q, want substring %q", joined, tc.wantSub)
			}
		})
	}
}

func TestCheckHTMLA11yAcceptsValidMarkup(t *testing.T) {
	valid := `<!doctype html>
<html>
<head><style>/* <th></th> */</style><script>const x = "<h3></h3>";</script></head>
<body>
  <header>
    <a href="../"><img src="../assets/ojas-tile-512.png" alt=""><span>ojas</span></a>
    <nav aria-label="Site"><a href="./">Ref</a></nav>
    <nav aria-label="Mobile site"><a href="./">Ref</a></nav>
  </header>
  <main>
    <h1>Page</h1>
    <p><a href="https://example.com"><img src="badge.svg" alt="Build passing"></a></p>
    <h2>Section</h2>
    <h3>Subsection</h3>
    <table><thead><tr><td></td><th><code>op</code></th></tr></thead></table>
    <pre><code>&lt;th&gt;&lt;/th&gt; <h3>ignored inside pre</h3></code></pre>
  </main>
</body>
</html>`
	if violations := checkHTMLA11y("valid.html", valid); len(violations) > 0 {
		t.Fatalf("valid markup reported violations: %v", violations)
	}
}

func TestRunRejectsHTMLA11yRegressions(t *testing.T) {
	cases := []struct {
		name    string
		mutate  func(files map[string]string)
		wantSub string
	}{
		{
			name: "skipped heading in markdown",
			mutate: func(files map[string]string) {
				files["README.md"] += "\n### Skipped Level\n\nBody.\n"
			},
			wantSub: "skipped heading level",
		},
		{
			name: "empty th in index.html",
			mutate: func(files map[string]string) {
				files["site/index.html"] += "\n<table><thead><tr><th></th></tr></thead></table>\n"
			},
			wantSub: "empty <th>",
		},
		{
			name: "duplicate nav label in index.html",
			mutate: func(files map[string]string) {
				files["site/index.html"] += "\n<nav aria-label=\"Site\"></nav><nav aria-label=\"Site\"></nav>\n"
			},
			wantSub: "duplicate <nav>",
		},
		{
			name: "redundant logo alt in index.html",
			mutate: func(files map[string]string) {
				files["site/index.html"] += "\n<a href=\"/\"><img src=\"logo.png\" alt=\"ojas\"><span>ojas</span></a>\n"
			},
			wantSub: "redundant <img alt=",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			files := baseFiles()
			tc.mutate(files)
			scratchRepo(t, files)
			for _, check := range []bool{true, false} {
				err := run(check)
				if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
					t.Errorf("check=%v: got %v, want error containing %q", check, err, tc.wantSub)
				}
			}
		})
	}
}

func TestCheckFailsOnStaleSnippets(t *testing.T) {
	scratchRepo(t, baseFiles())
	if err := run(false); err != nil {
		t.Fatal(err)
	}
	if err := run(true); err != nil {
		t.Fatalf("-check failed right after generating: %v", err)
	}

	// Drift the landing-page JS snippet.
	b, _ := os.ReadFile("site/index.html")
	if err := os.WriteFile("site/index.html", []byte(strings.Replace(string(b), `println!("landing")`, `println!("stale-landing")`, 1)), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := run(true); err == nil || !strings.Contains(err.Error(), "site/index.html") {
		t.Fatalf("stale landing snippet must fail -check, got %v", err)
	}
	if err := run(false); err != nil {
		t.Fatal(err)
	}

	// Drift the handbook markdown snippet.
	hb, _ := os.ReadFile("docs/handbook/using-ojas.md")
	if err := os.WriteFile("docs/handbook/using-ojas.md", []byte(strings.Replace(string(hb), `println!("handbook")`, `println!("stale-handbook")`, 1)), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := run(true); err == nil || !strings.Contains(err.Error(), "docs/handbook/using-ojas.md") {
		t.Fatalf("stale handbook snippet must fail -check, got %v", err)
	}
	if err := run(false); err != nil {
		t.Fatal(err)
	}
	if err := run(true); err != nil {
		t.Fatalf("-check failed after regenerating snippets: %v", err)
	}
}

func TestCheckFailsOnMissingCrateReadmeOrCatalog(t *testing.T) {
	t.Run("missing crate README fails", func(t *testing.T) {
		files := baseFiles()
		files["Cargo.toml"] = "[workspace]\nmembers = [\"ojas-a\", \"ojas-b\"]\n"
		files["README.md"] += "| [`ojas-b`](ojas-b) | second crate |\n"
		scratchRepo(t, files)
		for _, check := range []bool{true, false} {
			err := run(check)
			if err == nil || !strings.Contains(err.Error(), "ojas-b/README.md") {
				t.Errorf("check=%v: expected missing README error for ojas-b, got %v", check, err)
			}
		}
	})

	t.Run("missing root catalog row fails", func(t *testing.T) {
		files := baseFiles()
		files["Cargo.toml"] = "[workspace]\nmembers = [\"ojas-a\", \"ojas-b\"]\n"
		files["ojas-b/README.md"] = "# ojas-b\n\nSecond crate.\n"
		scratchRepo(t, files)
		for _, check := range []bool{true, false} {
			err := run(check)
			if err == nil || !strings.Contains(err.Error(), "missing from README.md catalog") {
				t.Errorf("check=%v: expected missing catalog error for ojas-b, got %v", check, err)
			}
		}
	})

	t.Run("internal crates are exempt", func(t *testing.T) {
		files := baseFiles()
		files["Cargo.toml"] = "[workspace]\nmembers = [\"ojas-a\", \"ojas-test-support\", \"xtask\"]\n"
		scratchRepo(t, files)
		if err := run(false); err != nil {
			t.Fatalf("internal crates should be exempt, got %v", err)
		}
		if err := run(true); err != nil {
			t.Fatalf("-check failed with internal crates: %v", err)
		}
	})
}

func TestMetalReluBackwardCapKey(t *testing.T) {
	caps, err := parseCapabilities([]byte(fixtureCaps), "fixture")
	if err != nil {
		t.Fatal(err)
	}
	got, err := caps.value("backend.metal.relu_backward_status")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(got, "forward and backward on CPU and Metal") {
		t.Fatalf("expected Metal relu_backward supported status, got %q", got)
	}

	refusing := strings.Replace(fixtureCaps, `"refusing_defaults": ["group_norm_backward"]`, `"refusing_defaults": ["group_norm_backward", "relu_backward"]`, 1)
	capsRefusing, err := parseCapabilities([]byte(refusing), "fixture-refusing")
	if err != nil {
		t.Fatal(err)
	}
	gotRefusing, err := capsRefusing.value("backend.metal.relu_backward_status")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(gotRefusing, "Metal refuses") {
		t.Fatalf("expected Metal relu_backward refusing status, got %q", gotRefusing)
	}
}

func TestHandbookRejectsStaleExtensionsTessl(t *testing.T) {
	files := baseFiles()
	files["docs/handbook/getting-started.md"] = "# Getting started\n\n`extensions/tessl` is a root workspace member.\n"
	scratchRepo(t, files)

	err := run(true)
	if err == nil {
		t.Fatal("expected sitegen -check to fail on stale extensions/tessl path in docs/handbook/")
	}
	if !strings.Contains(err.Error(), "extensions/tessl") || !strings.Contains(err.Error(), "docs/handbook/getting-started.md:3") {
		t.Fatalf("unexpected error: %v", err)
	}
}
