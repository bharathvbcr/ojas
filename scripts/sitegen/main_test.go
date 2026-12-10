package main

import (
	"os"
	"os/exec"
	"path/filepath"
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

func baseFiles() map[string]string {
	return map[string]string{
		"Cargo.toml":               "[workspace]\nmembers = [\"ojas-a\"]\n",
		"ojas-core/src/backend.rs": "pub const METAL_MAX_HEAD_DIM: u32 = 512;\npub const METAL_MAX_GENERAL_HEAD_DIM: u32 = 256;\nmacro_rules! with_backend_methods {\n    ($m:ident) => {\n        $m! {\n            pure fn id(&self);\n            op fn add(&self);\n            op fn mul(&self);\n        }\n    };\n}\n",
		"ojas-cpu/src/backend.rs":  "impl BackendCore for CpuBackend {\n    fn id(&self) {}\n    fn add(&self) {}\n}\n",
		"ojas-metal/src/backend.rs": "impl BackendCore for MetalBackend {\n    fn id(&self) {}\n    fn add(&self) {}\n}\n",
		"ojas-metal/src/lib.rs":    "//! Metal backend.\n",
		"ojas-wgpu/src/backend.rs": "impl BackendCore for WgpuBackend {\n    fn id(&self) {}\n}\n",
		"docs/data/test-runs.json": fixtureRuns,
		"README.md":                "# Project\n\nTests: <!--count:ws.passed-->0<!--/count-->.\n",
		"docs/status.md":           "# Status\n\n<!--count:ws.line-->0<!--/count-->\n",
		"docs/backends.md":         "# Backends\n\n| a | <!--count:crate.ojas-a-->0<!--/count--> |\n| - | - |\n",
		"site/index.html":          "<p><!--count:ws.passed-->0<!--/count--> and <!--count:go.passed-->0<!--/count--></p>\n",
		"ojas-a/README.md":         "# ojas-a\n\nA workspace crate with a long enough description to become the page summary.\n",
		"ojas-wgpu/README.md":      "# ojas-wgpu\n\nCounts: <!--count:crate.ojas-a-->0<!--/count-->.\n",
		"bench/README.md":          "# bench\n\nNot a workspace member, so it gets no crate page of its own here.\n",
		"go/README.md":             "# go\n\nNot a workspace member either, so no crate page is generated for it.\n",
		"notes/README.md":          "# notes\n\nAlso not a workspace member, so it is reached by a GitHub link only.\n",
		"site/assets/plots/p.svg":  "<svg/>",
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
	if want := "<p><!--count:ws.passed-->100<!--/count--> and <!--count:go.passed-->3<!--/count--></p>\n"; string(b) != want {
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

func TestHandbookPagesCollectedAndOrdered(t *testing.T) {
	files := baseFiles()
	files["docs/handbook/README.md"] = "# Handbook\n\nOverview of the onboarding handbook.\n"
	files["docs/handbook/why-ojas.md"] = "# Why ojas\n\nPrinciples and architecture.\n"
	files["docs/handbook/getting-started.md"] = "# Getting started\n\nCheckout and first build.\n"
	scratchRepo(t, files)
	// Write an untracked handbook file; collect must ignore it.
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
	var hbSlugs []string
	for _, d := range docs {
		if d.Cat == "handbook" {
			hbSlugs = append(hbSlugs, d.Slug)
		}
	}
	want := "handbook,handbook-getting-started,handbook-why-ojas"
	if got := strings.Join(hbSlugs, ","); got != want {
		t.Fatalf("handbook slugs = %q, want %q", got, want)
	}
}

func TestExtractSourceFactsFromRustAndCargo(t *testing.T) {
	backendRS := `
pub const METAL_MAX_HEAD_DIM: u32 = 512;
pub const METAL_MAX_GENERAL_HEAD_DIM: u32 = 256;
macro_rules! with_backend_methods {
    ($m:ident) => {
        $m! {
            pure fn id(&self);
            pure fn budget(&self);
            op fn linear_forward(&self);
            op fn causal_sdpa_forward(&self);
        }
    };
}
`
	n, err := extractBackendMethodCount(backendRS)
	if err != nil || n != 4 {
		t.Fatalf("extractBackendMethodCount = %d, %v; want 4, nil", n, err)
	}
	if _, err := extractBackendMethodCount("fn nope() {}"); err == nil {
		t.Fatal("extractBackendMethodCount accepted input without with_backend_methods!")
	}

	implRS := `
impl BackendCore for MetalBackend {
    fn id(&self) {}
    fn budget(&self) {}
}
impl BackendModule for MetalBackend {
    fn linear_forward(&self) {}
}
impl OtherTrait for MetalBackend {
    fn ignored(&self) {}
}
`
	if got := countBackendOverrides(implRS, "MetalBackend"); got != 3 {
		t.Fatalf("countBackendOverrides = %d, want 3", got)
	}
	if got := countBackendOverrides(implRS, "CpuBackend"); got != 0 {
		t.Fatalf("countBackendOverrides(CpuBackend) = %d, want 0", got)
	}

	maxHD, genHD, err := extractMetalHeadDims("//! `METAL_MAX_HEAD_DIM` (512)", backendRS)
	if err != nil || maxHD != 512 || genHD != 256 {
		t.Fatalf("extractMetalHeadDims = (%d, %d, %v), want (512, 256, nil)", maxHD, genHD, err)
	}
	maxHD2, genHD2, err := extractMetalHeadDims("pub const METAL_MAX_HEAD_DIM: u32 = 1024;\npub const METAL_MAX_GENERAL_HEAD_DIM: u32 = 512;\n", "")
	if err != nil || maxHD2 != 1024 || genHD2 != 512 {
		t.Fatalf("extractMetalHeadDims(lib.rs const) = (%d, %d, %v), want (1024, 512, nil)", maxHD2, genHD2, err)
	}
	if _, _, err := extractMetalHeadDims("", ""); err == nil {
		t.Fatal("extractMetalHeadDims accepted missing constants")
	}

	cargo := `
[dependencies]
ojas-core = { path = "../ojas-core" }
gusset = { package = "gusset", path = "../../../devtools/gusset/crates/gusset" }
[target.'cfg(target_os = "macos")'.dependencies]
tessl = { path = "../../tessl", optional = true }
# commented = { path = "../../ignored" }
`
	paths, names := parseSiblingPathDeps("ojas-metal", cargo)
	if got := strings.Join(paths, ","); got != "../../../devtools/gusset/crates/gusset,../../tessl" {
		t.Fatalf("paths = %q", got)
	}
	if got := strings.Join(names, ","); got != "gusset,tessl" {
		t.Fatalf("names = %q", got)
	}
}

func TestFactSpanGenerationAndValidation(t *testing.T) {
	f := &sourceFacts{
		BackendMethods:     120,
		CpuOverrides:       110,
		MetalOverrides:     118,
		WgpuOverrides:      60,
		MetalMaxHeadDim:    512,
		MetalMaxGenHeadDim: 256,
		RequiredSiblings:   []string{"gusset", "tessl"},
	}
	in := "Metal: <!--fact:backend.metal.overrides-->0<!--/fact--> of <!--fact:backend.methods-->0<!--/fact-->; " +
		"head dim <!--fact:metal.max_head_dim-->0<!--/fact-->/<!--fact:metal.max_general_head_dim-->0<!--/fact-->; " +
		"siblings: <!--fact:siblings.required-->none<!--/fact-->"
	want := "Metal: <!--fact:backend.metal.overrides-->118<!--/fact--> of <!--fact:backend.methods-->120<!--/fact-->; " +
		"head dim <!--fact:metal.max_head_dim-->512<!--/fact-->/<!--fact:metal.max_general_head_dim-->256<!--/fact-->; " +
		"siblings: <!--fact:siblings.required-->gusset, tessl<!--/fact-->"
	got, n, err := applyFacts(in, f)
	if err != nil || n != 5 || got != want {
		t.Fatalf("applyFacts = (%q, %d, %v), want (%q, 5, nil)", got, n, err, want)
	}
	again, _, err := applyFacts(got, f)
	if err != nil || again != got {
		t.Fatalf("applyFacts not idempotent: %v", err)
	}
	for name, bad := range map[string]string{
		"unknown key":   "<!--fact:no.such.key-->1<!--/fact-->",
		"unclosed":      "<!--fact:backend.methods-->120",
		"stray close":   "120<!--/fact-->",
		"nested":        "<!--fact:backend.methods-->1<!--fact:metal.max_head_dim-->2<!--/fact--><!--/fact-->",
		"spaced marker": "<!-- fact:backend.methods -->120<!--/fact-->",
	} {
		if _, _, err := applyFacts(bad, f); err == nil {
			t.Errorf("%s: applyFacts accepted %q", name, bad)
		}
	}
}

func TestUnmarkedFactsDetection(t *testing.T) {
	in := "Marked: <!--fact:backend.metal.overrides-->118<!--/fact--> of the <!--fact:backend.methods-->120<!--/fact--> Backend methods.\n" +
		"Unmarked 1: 101 of the 107 Backend methods.\n" +
		"Unmarked 2: 118 `Backend` methods and 118 trait methods.\n" +
		"Unmarked 3: CPU overrides 97 of 107 methods.\n" +
		"Benign: 512 tokens, 256 threads, 107 rows.\n"
	got := unmarkedFacts(in)
	want := []string{
		`line 2: "101 of the 107 Backend methods"`,
		`line 3: "118 ` + "`Backend`" + ` methods"`,
		`line 3: "118 trait methods"`,
		`line 4: "CPU overrides 97 of 107"`,
	}
	if strings.Join(got, "|") != strings.Join(want, "|") {
		t.Fatalf("unmarkedFacts:\n got  %q\n want %q", got, want)
	}
}

func TestCheckFailsOnStaleFactSpanAndUnmarkedFact(t *testing.T) {
	files := baseFiles()
	files["docs/op-coverage.md"] = "# Op Coverage\n\nMethods: <!--fact:backend.methods-->999<!--/fact-->.\n"
	scratchRepo(t, files)
	if err := run(true); err == nil {
		t.Fatal("-check passed with stale fact span")
	}
	if err := run(false); err != nil {
		t.Fatal(err)
	}
	if err := run(true); err != nil {
		t.Fatalf("-check failed after regenerating: %v", err)
	}
	b, _ := os.ReadFile("docs/op-coverage.md")
	if !strings.Contains(string(b), "<!--fact:backend.methods-->3<!--/fact-->") {
		t.Fatalf("fact span not updated: %s", b)
	}

	// Introducing an unmarked Backend method count must fail -check.
	if err := os.WriteFile("docs/op-coverage.md", append(b, []byte("\nStale: 107 Backend methods.\n")...), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := run(true); err == nil || !strings.Contains(err.Error(), "unmarked capability count") {
		t.Fatalf("expected unmarked capability count error, got %v", err)
	}
}

func TestRecordedFactFilesAreValid(t *testing.T) {
	t.Chdir("../..")
	members, err := workspaceMembersFile("Cargo.toml")
	if err != nil {
		t.Fatal(err)
	}
	facts, err := loadSourceFacts(members)
	if err != nil {
		t.Fatal(err)
	}
	if facts.BackendMethods != 120 || facts.CpuOverrides != 110 || facts.MetalOverrides != 118 || facts.WgpuOverrides != 60 {
		t.Fatalf("unexpected backend counts: %+v", facts)
	}
	if facts.MetalMaxHeadDim != 512 || facts.MetalMaxGenHeadDim != 256 {
		t.Fatalf("unexpected Metal head dims: %+v", facts)
	}
	if got := strings.Join(facts.RequiredSiblings, ","); got != "gusset,tessl" {
		t.Fatalf("RequiredSiblings = %q, want gusset,tessl", got)
	}
	for _, p := range factFiles {
		raw, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		gen, n, err := applyFacts(string(raw), facts)
		if err != nil || n == 0 {
			t.Errorf("%s: fact spans=%d err=%v", p, n, err)
		}
		if hits := unmarkedFacts(gen); len(hits) > 0 {
			t.Errorf("%s: unmarked capability counts: %v", p, hits)
		}
	}
}

