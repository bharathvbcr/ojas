package main

import (
	"bytes"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// Run from the repository root:
//
//	go test scripts/benchreport/main.go scripts/benchreport/main_test.go
//
// The want* goldens and fixtureRun at the end of this file were printed by
// the Python this tool replaced (bench/aggregate.py and bench/plotlib.py),
// run as the oracle on the same inputs before it was removed.

func TestPythonNumberText(t *testing.T) {
	// From Python 3.14: repr(v), format(v, "g"), format(v, ".3g").
	cases := []struct {
		v           float64
		repr, g, g3 string
	}{
		{0, "0.0", "0", "0"},
		{1, "1.0", "1", "1"},
		{100, "100.0", "100", "100"},
		{1000, "1000.0", "1000", "1e+03"},
		{1e6, "1000000.0", "1e+06", "1e+06"},
		{0.5, "0.5", "0.5", "0.5"},
		{0.0001, "0.0001", "0.0001", "0.0001"},
		{0.00001, "1e-05", "1e-05", "1e-05"},
		{123456, "123456.0", "123456", "1.23e+05"},
		{1234567, "1234567.0", "1.23457e+06", "1.23e+06"},
		{2.5e-05, "2.5e-05", "2.5e-05", "2.5e-05"},
		{12.3456, "12.3456", "12.3456", "12.3"},
		{99.95, "99.95", "99.95", "100"},
		{1e16, "1e+16", "1e+16", "1e+16"},
		{1.5e16, "1.5e+16", "1.5e+16", "1.5e+16"},
		{93.5, "93.5", "93.5", "93.5"},
		{190.39999999999998, "190.39999999999998", "190.4", "190"},
	}
	for _, c := range cases {
		if got := pyRepr(c.v); got != c.repr {
			t.Errorf("pyRepr(%v) = %q, want %q", c.v, got, c.repr)
		}
		if got := pyG(c.v, 6); got != c.g {
			t.Errorf("pyG(%v, 6) = %q, want %q", c.v, got, c.g)
		}
		if got := pyG(c.v, 3); got != c.g3 {
			t.Errorf("pyG(%v, 3) = %q, want %q", c.v, got, c.g3)
		}
	}
	if got := pyCapitalize("contended (other jobs running; the README says -2 supersedes it)"); got != "Contended (other jobs running; the readme says -2 supersedes it)" {
		t.Errorf("pyCapitalize = %q", got)
	}
	if got := prefix("abcé", 4); got != "abcé" {
		t.Errorf("prefix kept %q", got)
	}
	if got := prefix("abcéz", 4); got != "abcé" {
		t.Errorf("prefix cut %q", got)
	}
}

func writeRun(t *testing.T, files map[string]string) string {
	t.Helper()
	dir := t.TempDir()
	for name, body := range files {
		p := filepath.Join(dir, name)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

func TestAggregateMatchesPythonOracle(t *testing.T) {
	dir := writeRun(t, fixtureRun)
	var out, errb bytes.Buffer
	code := runAggregate([]string{dir}, &out, &errb)
	got := strings.ReplaceAll(out.String(), dir, "RUN")
	if got != wantAggregate {
		t.Errorf("aggregate output differs from the Python oracle\n--- got\n%s\n--- want\n%s", got, wantAggregate)
	}
	// The fixture has a refused row, a crashed round and a torch failure, so
	// the run is incomplete and must say so through the exit status.
	if code != 1 || !strings.Contains(errb.String(), "incomplete") {
		t.Errorf("exit %d, stderr %q; want 1 and an incomplete-rows message", code, errb.String())
	}
}

func TestAggregateCompleteRunExitsZero(t *testing.T) {
	dir := writeRun(t, map[string]string{
		"round1/a.jsonl": `{"runtime":"ojas-metal","row":"add","status":"ok","min_ms":1,"median_ms":1}` + "\n" +
			`{"runtime":"torch-mps","row":"add","status":"ok","min_ms":2,"median_ms":2}` + "\n",
	})
	var out, errb bytes.Buffer
	if code := runAggregate([]string{dir}, &out, &errb); code != 0 {
		t.Fatalf("exit %d, stderr %q", code, errb.String())
	}
	if !strings.Contains(out.String(), "| add | 1.000 / 1.000 | 2.000 / 2.000 | 2.00x [2.00-2.00] |") {
		t.Errorf("unexpected summary:\n%s", out.String())
	}
}

func TestAggregateFailsLoudly(t *testing.T) {
	cases := map[string]map[string]string{
		"empty directory":       {"README": "no rounds here"},
		"malformed json":        {"round1/a.jsonl": "{not json}\n"},
		"record without row":    {"round1/a.jsonl": `{"runtime":"ojas-metal","status":"ok"}` + "\n"},
		"bad round directory":   {"roundX/a.jsonl": `{"runtime":"ojas-metal","row":"a","status":"ok","min_ms":1,"median_ms":1}` + "\n"},
		"load record lacks key": {"round1/a.jsonl": "", "load.jsonl": `{"round":1,"lane":"x"}` + "\n"},
		"ok row without median": {"round1/a.jsonl": `{"runtime":"ojas-metal","row":"a","status":"ok","min_ms":1}` + "\n" +
			`{"runtime":"torch-mps","row":"a","status":"ok","min_ms":1,"median_ms":1}` + "\n"},
	}
	for name, files := range cases {
		dir := writeRun(t, files)
		var out, errb bytes.Buffer
		if code := runAggregate([]string{dir}, &out, &errb); code == 0 {
			t.Errorf("%s: exit 0, stdout %q", name, out.String())
		}
	}
	var out, errb bytes.Buffer
	if code := runAggregate(nil, &out, &errb); code != 2 {
		t.Errorf("no arguments: exit %d, want 2", code)
	}
}

// Retry policy (card ft-500a9c66, criterion 2): when one key has an ok record
// and an error record, the ok record is the measurement, whichever came
// first, and stderr names both sources as file:line.
const (
	retryOjas  = `{"runtime":"ojas-metal","row":"add","status":"ok","min_ms":1,"median_ms":1}` + "\n"
	retryTorch = `{"runtime":"torch-mps","row":"add","status":"ok","min_ms":2,"median_ms":2}` + "\n"
	retryErr   = `{"runtime":"torch-mps","row":"add","status":"error","detail":"OSError(28, 'No space left on device')"}` + "\n"
)

func TestRetryOkThenErrorResolvesToOk(t *testing.T) {
	dir := writeRun(t, map[string]string{"round1/torch-mps.jsonl": retryOjas + retryTorch + retryErr})
	var out, errb bytes.Buffer
	code := runAggregate([]string{dir}, &out, &errb)
	if code != 0 {
		t.Fatalf("exit %d, stderr %q; want 0 (the ok row stands)", code, errb.String())
	}
	if !strings.Contains(out.String(), "| add | 1.000 / 1.000 | 2.000 / 2.000 | 2.00x [2.00-2.00] |") || strings.Contains(out.String(), "No space left") {
		t.Errorf("ok row did not win:\n%s", out.String())
	}
}

func TestRetryErrorThenOkResolvesToOk(t *testing.T) {
	dir := writeRun(t, map[string]string{"round1/torch-mps.jsonl": retryOjas + retryErr + retryTorch})
	var out, errb bytes.Buffer
	code := runAggregate([]string{dir}, &out, &errb)
	if code != 0 {
		t.Fatalf("exit %d, stderr %q; want 0 (the ok row stands)", code, errb.String())
	}
	if !strings.Contains(out.String(), "| add | 1.000 / 1.000 | 2.000 / 2.000 | 2.00x [2.00-2.00] |") || strings.Contains(out.String(), "No space left") {
		t.Errorf("ok row did not win:\n%s", out.String())
	}
}

func TestRetryNoteNamesBothSources(t *testing.T) {
	for name, body := range map[string]string{
		"ok then error": retryOjas + retryTorch + retryErr,
		"error then ok": retryOjas + retryErr + retryTorch,
	} {
		dir := writeRun(t, map[string]string{"round1/torch-mps.jsonl": body})
		var out, errb bytes.Buffer
		runAggregate([]string{dir}, &out, &errb)
		src := filepath.Join(dir, "round1", "torch-mps.jsonl")
		lines := strings.Split(strings.TrimSpace(errb.String()), "\n")
		if len(lines) != 1 {
			t.Errorf("%s: stderr has %d lines, want one note:\n%s", name, len(lines), errb.String())
			continue
		}
		for _, want := range []string{src + ":2", src + ":3", "retried"} {
			if !strings.Contains(lines[0], want) {
				t.Errorf("%s: note %q lacks %q", name, lines[0], want)
			}
		}
	}
}

// The shape of bench/results/2026-10-01-r3/round2/torch-mps.jsonl lines
// 107-109: an info row for the row, the ok measurement, then an error row
// for the same key (the disk filled up).
func TestRetryR3Round2TorchMpsShape(t *testing.T) {
	const row = "linear_ce_c4096x50304"
	dir := writeRun(t, map[string]string{
		"round1/ojas-metal.jsonl": `{"runtime":"ojas-metal","row":"` + row + `","status":"ok","min_ms":100.0,"median_ms":110.0}` + "\n",
		"round1/torch-mps.jsonl":  `{"runtime":"torch-mps","row":"` + row + `","status":"ok","min_ms":202.62350000848528,"median_ms":205.3510624973569,"iters":20,"warmup":5}` + "\n",
		"round2/ojas-metal.jsonl": `{"runtime":"ojas-metal","row":"` + row + `","status":"ok","min_ms":100.0,"median_ms":110.0}` + "\n",
		"round2/torch-mps.jsonl": `{"runtime":"torch-mps","row":"_load","status":"info","for":"` + row + `","when":"before","load":"18.77 20.30 21.43","gpu_util_pct":100}` + "\n" +
			`{"runtime":"torch-mps","row":"` + row + `","status":"ok","min_ms":212.8803339874139,"median_ms":232.62883350253105,"iters":20,"warmup":5}` + "\n" +
			`{"runtime":"torch-mps","row":"` + row + `","status":"error","detail":"OSError(28, 'No space left on device')"}` + "\n",
	})
	var out, errb bytes.Buffer
	code := runAggregate([]string{dir}, &out, &errb)
	if code != 0 || strings.Contains(out.String(), "No space left") || strings.Contains(out.String(), "partial") {
		t.Errorf("exit %d; the r3 round2 error row replaced the ok row\nstdout:\n%s\nstderr:\n%s", code, out.String(), errb.String())
	}
	if !strings.Contains(errb.String(), filepath.Join(dir, "round2", "torch-mps.jsonl")+":2") ||
		!strings.Contains(errb.String(), filepath.Join(dir, "round2", "torch-mps.jsonl")+":3") {
		t.Errorf("stderr does not name round2/torch-mps.jsonl lines 2 and 3:\n%s", errb.String())
	}
}

// Error then error and ok then ok are not retries: the later record still
// replaces the earlier one, and no retry note is written.
func TestRetryDoesNotChangeSameStatusDuplicates(t *testing.T) {
	errA := `{"runtime":"torch-mps","row":"add","status":"error","detail":"err-one"}` + "\n"
	errB := `{"runtime":"torch-mps","row":"add","status":"error","detail":"err-two"}` + "\n"
	dir := writeRun(t, map[string]string{"round1/torch-mps.jsonl": retryOjas + errA + errB})
	var out, errb bytes.Buffer
	code := runAggregate([]string{dir}, &out, &errb)
	if code != 1 || !strings.Contains(out.String(), "err-two") || strings.Contains(out.String(), "err-one") || strings.Contains(errb.String(), "retried") {
		t.Errorf("error then error: exit %d\nstdout:\n%s\nstderr:\n%s", code, out.String(), errb.String())
	}

	okB := `{"runtime":"torch-mps","row":"add","status":"ok","min_ms":4,"median_ms":4}` + "\n"
	dir = writeRun(t, map[string]string{"round1/torch-mps.jsonl": retryOjas + retryTorch + okB})
	out.Reset()
	errb.Reset()
	code = runAggregate([]string{dir}, &out, &errb)
	if code != 0 || !strings.Contains(out.String(), "| add | 1.000 / 1.000 | 4.000 / 4.000 | 4.00x [4.00-4.00] |") || errb.Len() != 0 {
		t.Errorf("ok then ok: exit %d\nstdout:\n%s\nstderr:\n%s", code, out.String(), errb.String())
	}
}

func TestChartsMatchPythonOracle(t *testing.T) {
	u := func(f float64) *float64 { return &f }
	rows := []ratioRow{
		{name: "fast row with a long name that runs past forty-six code points é", v: 0.42, lo: u(0.4), hi: u(0.5), mid: u(0.45)},
		{name: "slow & <noisy>", v: 3.3, lo: u(2.9), hi: u(4.1), mid: u(3.2), hollow: true},
		{name: "parity", v: 1.02},
		{name: "tiny", v: 0.9999, color: "#123456"},
	}
	if got, ok := ratioChart(rows, "Ratio & <title>", "sub", band); !ok || got != wantRatioSVG {
		t.Errorf("ratio chart differs from the Python oracle\n--- got\n%s", got)
	}
	groups := []group{
		{"first group", []*float64{u(1.5), nil, u(0), u(2500), u(0.003), u(7)}},
		{"second", []*float64{u(12), u(0.75), u(3), nil, u(99.95), u(123456)}},
	}
	ser := []series{{"alpha series", blue}, {"beta series name", orange}, {"gamma µs", green},
		{"delta delta delta delta", red}, {"epsilon", "#7b5ea7"}, {"zeta zeta zeta zeta zeta", "#8c564b"}}
	if got, ok := groupedChart(groups, ser, "Grouped", "values", "µs"); !ok || got != wantGroupedSVG {
		t.Errorf("grouped chart differs from the Python oracle\n--- got\n%s", got)
	}
	pts := func(xy ...float64) []pt {
		var out []pt
		for i := 0; i < len(xy); i += 2 {
			out = append(out, pt{u(xy[i]), u(xy[i+1])})
		}
		return out
	}
	lines := []lineSeries{{"min", blue, pts(1, 9.5, 2, 12.25, 5, 30, 3, 20)}, {"empty", red, pts(0, 1)},
		{"med", orange, pts(1, 11, 5, 38)}}
	if got, ok, err := lineChart(lines, "Lines", "sub", "threads", "µs", false, false); err != nil || !ok || got != wantLineSVG {
		t.Errorf("linear line chart differs from the Python oracle (err %v)\n--- got\n%s", err, got)
	}
	if got, ok, err := lineChart(lines, "Lines", "sub", "threads", "µs", true, true); err != nil || !ok || got != wantLogLineSVG {
		t.Errorf("log line chart differs from the Python oracle (err %v)\n--- got\n%s", err, got)
	}
	if _, ok := ratioChart(nil, "t", "s", band); ok {
		t.Error("an empty ratio chart was drawn")
	}
	if _, ok := groupedChart([]group{{"a", []*float64{nil, u(0)}}}, ser[:2], "t", "s", "ms"); ok {
		t.Error("a grouped chart with no values was drawn")
	}
	if _, _, err := lineChart([]lineSeries{{"x", blue, []pt{{nil, u(1)}}}}, "t", "s", "x", "y", true, true); err == nil {
		t.Error("a point with no x value was accepted")
	}
}

func TestParsePairedRecordsUnchartedRows(t *testing.T) {
	text := "3 rounds.\n\n### ojas-metal vs torch-mps\n\n| row | a | b | c |\n| :-- | --: | --: | :-- |\n" +
		"| add | 1.000 / 2.000 | 3.000 / 4.000 | 2.00x [1.50-2.50] | 1% / 2% | noisy - not quoted | - |\n" +
		"| mm | - | - | - | - | **r1 ojas refused: too big** | - |\n" +
		"| tiny | 1.000 / 400.0 | 1.000 / 2.000 | 0.01x [0.00-0.02] | 1% / 2% |  | - |\n"
	missing := map[string][]missRow{}
	ls, err := parsePaired(text, missing)
	if err != nil {
		t.Fatal(err)
	}
	rows := ls.rows["ojas-metal vs torch-mps"]
	if len(rows) != 2 || !rows[0].hollow || rows[0].lo == nil || *rows[0].lo != 1/2.5 {
		t.Fatalf("rows %+v", rows)
	}
	// Under 0.05x the printed ratio is too coarse: the medians' ratio is used, with no whisker.
	if rows[1].v != 200 || rows[1].lo != nil {
		t.Errorf("tiny row %+v", rows[1])
	}
	if m := missing["ojas-metal vs torch-mps"]; len(m) != 1 || m[0].row != "mm" || m[0].reason != "r1 ojas refused: too big**" { // Python's lstrip("* "): the closing ** stays

		t.Errorf("missing %+v", m)
	}
}

func summarize1(t *testing.T, cmd string, args ...string) (string, string, int) {
	t.Helper()
	var out, errb bytes.Buffer
	code := runSummary(summaries[cmd], args, &out, &errb)
	return out.String(), errb.String(), code
}

func TestSummariesMatchPythonOracle(t *testing.T) {
	dir := writeRun(t, summaryFixture)
	p := func(s string) string { return filepath.Join(dir, s) }
	cases := []struct {
		name, want string
		cmd        string
		args       []string
	}{
		{"bench-ops", wantBenchOps, "bench-ops", []string{"-parity", p("ops/parity.txt"), p("ops/r1.txt"), p("ops/r2.txt"), p("ops/t1.txt"), p("ops/t2.txt")}},
		{"cpu-ab", wantCPUAB, "cpu-ab", []string{p("hot")}},
		{"sweep-fit", wantSweepFit, "sweep-fit", []string{p("sweep")}},
		{"decode-ab", wantDecodeAB, "decode-ab", []string{p("dec"), "min_ms"}},
	}
	// The oracle printed the table and always exited 0. Its sweep-fit input has
	// a torch-mps record with status "failed", which now fails the run (the
	// text on stdout is still the oracle's).
	wantCode := map[string]int{"sweep-fit": 1}
	for _, c := range cases {
		got, stderr, code := summarize1(t, c.cmd, c.args...)
		got = strings.ReplaceAll(got, dir, "FX")
		if code != wantCode[c.name] || got != c.want {
			t.Errorf("%s: exit %d (%s); output differs from the Python oracle\n--- got\n%s\n--- want\n%s", c.name, code, stderr, got, c.want)
		}
	}
}

func TestPySumIsCompensated(t *testing.T) {
	tenths := make([]pyNumber, 10)
	for i := range tenths {
		tenths[i] = pyNumber{f: 0.1}
	}
	if got := pySum(tenths); got != wantSumTenths {
		t.Errorf("sum of ten 0.1 = %v, Python says %v", got, wantSumTenths)
	}
	if got := pySum([]pyNumber{{f: 1e16}, {f: 1}, {f: -1e16}}); got != wantSumCancel {
		t.Errorf("sum(1e16, 1, -1e16) = %v, Python says %v", got, wantSumCancel)
	}
	if got := pySum([]pyNumber{{isInt: true}, {isInt: true, i: 3}}); got != 3 {
		t.Errorf("int sum = %v", got)
	}
}

func TestSummariesFailLoudly(t *testing.T) {
	cases := []struct {
		name  string
		files map[string]string
		cmd   string
		args  func(dir string) []string
	}{
		{"cpu-ab-linux cell without its after lane", map[string]string{"ops-1-base.txt": "OJAS_OP op=a dir=fwd threads=1 min_ms=1\n"},
			"cpu-ab-linux", func(d string) []string { return []string{d} }},
		{"bpe without the base lane", map[string]string{"r1_a.txt": "digest=ab tiktoken_parity=ok documents_matched=1/1\n| encode_docs | 1 | x | 2 | 3 |\n"},
			"bpe", func(d string) []string { return []string{d, "base"} }},
		{"bpe file without a digest", map[string]string{"r1_base.txt": "| encode_docs | 1 | x | 2 | 3 |\n"},
			"bpe", func(d string) []string { return []string{d, "base"} }},
		{"attn-ab round without its control", map[string]string{"ab.txt": "AB round=1 tree=old backend=metal shape=s window=full bwd_min=1 fwd_min=1\n" +
			"AB round=1 tree=new backend=metal shape=s window=full bwd_min=1 fwd_min=1\n"},
			"attn-ab", func(d string) []string { return []string{filepath.Join(d, "ab.txt")} }},
		{"decode-ab blank line", map[string]string{"round1/metal-before.jsonl": "\n"},
			"decode-ab", func(d string) []string { return []string{d} }},
		{"sweep-fit bad record", map[string]string{"round1/a.jsonl": `{"runtime":"x"}` + "\n"},
			"sweep-fit", func(d string) []string { return []string{d} }},
		{"bench-ops op line without threads", map[string]string{"r.txt": "OJAS_OP op=a dir=fwd shape=[1] min_ms=1\n"},
			"bench-ops", func(d string) []string { return []string{filepath.Join(d, "r.txt")} }},
	}
	for _, c := range cases {
		dir := writeRun(t, c.files)
		out, _, code := summarize1(t, c.cmd, c.args(dir)...)
		if code != 1 || out != "" {
			t.Errorf("%s: exit %d, stdout %q; want 1 and nothing on stdout", c.name, code, out)
		}
	}
	if _, _, code := summarize1(t, "bpe", "only-one-arg"); code != 2 {
		t.Errorf("bpe with one argument: exit %d, want 2", code)
	}
	// A record that is neither ok nor info is printed and fails the run.
	dir := writeRun(t, map[string]string{
		"round1/metal-before.jsonl": `{"row":"gen_prefill_p32","status":"ok","min_ms":1,"median_ms":1}` + "\n" + `{"row":"gen_x","status":"crash"}` + "\n",
		"round1/metal-after.jsonl":  `{"row":"gen_prefill_p32","status":"ok","min_ms":1,"median_ms":1}` + "\n",
	})
	out, stderr, code := summarize1(t, "decode-ab", dir)
	if code != 1 || !strings.Contains(out, `PROBLEM metal before 1 {"row":"gen_x","status":"crash"}`) || !strings.Contains(stderr, "neither ok nor info") {
		t.Errorf("decode-ab problem record: exit %d\n%s\n%s", code, out, stderr)
	}
}

const (
	okRow  = `{"runtime":"ojas-metal","row":"add","status":"ok","min_ms":1,"median_ms":1}` + "\n"
	okTorc = `{"runtime":"torch-mps","row":"add","status":"ok","min_ms":2,"median_ms":2}` + "\n"
	rowMM  = `{"runtime":"ojas-metal","row":"mm","status":"ok","min_ms":3,"median_ms":3}` + "\n"
	torcMM = `{"runtime":"torch-mps","row":"mm","status":"ok","min_ms":6,"median_ms":6}` + "\n"
)

// Criterion 1: the rows of a cross-run check are the union over every run, not
// the first run's rows. A row that only run B has shows NO DATA for run A and
// makes the check incomplete.
func TestCrossRunReportsRowOnlyInLaterRun(t *testing.T) {
	a := writeRun(t, map[string]string{"round1/a.jsonl": okRow + okTorc})
	b := writeRun(t, map[string]string{"round1/a.jsonl": okRow + okTorc + rowMM + torcMM})
	var out, errb bytes.Buffer
	code := runAggregate([]string{a, b}, &out, &errb)
	if !strings.Contains(out.String(), "| mm | NO DATA | 2.00x [2.00-2.00] |") {
		t.Errorf("row mm, only in run B, is not reported:\n%s", out.String())
	}
	if code != 1 || !strings.Contains(errb.String(), "incomplete") {
		t.Errorf("exit %d, stderr %q; want 1 and an incomplete-rows message", code, errb.String())
	}
}

// The row order is the first run's, then the rows later runs add, in order.
func TestCrossRunRowOrderIsFirstRunThenAdditions(t *testing.T) {
	a := writeRun(t, map[string]string{"round1/a.jsonl": rowMM + torcMM})
	b := writeRun(t, map[string]string{"round1/a.jsonl": okRow + okTorc + rowMM + torcMM})
	var out, errb bytes.Buffer
	runAggregate([]string{a, b}, &out, &errb)
	mm, add := strings.Index(out.String(), "| mm |"), strings.Index(out.String(), "| add |")
	if mm < 0 || add < 0 || mm > add {
		t.Errorf("want mm (run A) before add (added by run B):\n%s", out.String())
	}
}

// Criterion 1: a run directory with no records is refused, whichever position
// it is in. An empty first run used to give a header-only table and exit 0.
func TestCrossRunRefusesEmptyRun(t *testing.T) {
	full := writeRun(t, map[string]string{"round1/a.jsonl": okRow + okTorc})
	empty := writeRun(t, map[string]string{"round1/a.jsonl": "\n"})
	for name, args := range map[string][]string{"first": {empty, full}, "second": {full, empty}, "only": {empty}} {
		var out, errb bytes.Buffer
		code := runAggregate(args, &out, &errb)
		if code != 1 || out.String() != "" || !strings.Contains(errb.String(), "no records read from "+empty) {
			t.Errorf("%s run empty: exit %d, stdout %q, stderr %q; want 1, nothing on stdout, and the directory named", name, code, out.String(), errb.String())
		}
	}
}

// Criterion 2: every summary refuses an input that holds no records, naming
// the path, instead of printing a header-only table and exiting 0.
func TestSummariesRefuseEmptyInput(t *testing.T) {
	cases := []struct {
		name  string
		files map[string]string
		cmd   string
		args  func(dir string) []string
	}{
		{"bench-ops log without op lines", map[string]string{"r.txt": "noise\n"}, "bench-ops",
			func(d string) []string { return []string{filepath.Join(d, "r.txt")} }},
		{"cpu-ab directory without lane files", map[string]string{"notes.txt": "x\n"}, "cpu-ab",
			func(d string) []string { return []string{d} }},
		{"cpu-ab lane files without op lines", map[string]string{"ops-1-after.txt": "noise\n"}, "cpu-ab",
			func(d string) []string { return []string{d} }},
		{"cpu-ab-linux directory without lane files", map[string]string{"notes.txt": "x\n"}, "cpu-ab-linux",
			func(d string) []string { return []string{d} }},
		{"attn-ab file without AB lines", map[string]string{"ab.txt": "noise\n"}, "attn-ab",
			func(d string) []string { return []string{filepath.Join(d, "ab.txt")} }},
		{"bpe directory without lane files", map[string]string{"notes.txt": "x\n"}, "bpe",
			func(d string) []string { return []string{d, "base"} }},
		{"decode-ab directory without rounds", map[string]string{"notes.txt": "x\n"}, "decode-ab",
			func(d string) []string { return []string{d} }},
		{"decode-ab rounds without records", map[string]string{"round1/metal-before.jsonl": "\n"}, "decode-ab",
			func(d string) []string { return []string{d} }},
		{"sweep-fit directory without rounds", map[string]string{"notes.txt": "x\n"}, "sweep-fit",
			func(d string) []string { return []string{d} }},
	}
	for _, c := range cases {
		dir := writeRun(t, c.files)
		out, stderr, code := summarize1(t, c.cmd, c.args(dir)...)
		if code != 1 || out != "" || !strings.Contains(stderr, "no ") || !strings.Contains(stderr, dir) {
			t.Errorf("%s: exit %d, stdout %q, stderr %q; want 1, nothing on stdout, and a refusal naming %s", c.name, code, out, stderr, dir)
		}
	}
}

// Criterion 2: sweep-fit counts the records that are neither ok nor info and
// fails the run on them; it used to return 0 whatever the records said.
func TestSweepFitFailsOnProblemRecords(t *testing.T) {
	good := `{"runtime":"ojas-metal","row":"sweep_silu_n1","status":"ok","min_ms":1,"median_ms":1}` + "\n"
	bad := `{"runtime":"torch-mps","row":"sweep_silu_n1","status":"failed","detail":"x"}` + "\n"
	crash := `{"runtime":"ojas-metal","row":"_process","status":"crash","exit":139}` + "\n"
	for name, body := range map[string]string{"failed record": good + bad, "crash record": good + crash} {
		dir := writeRun(t, map[string]string{"round1/m.jsonl": body})
		out, stderr, code := summarize1(t, "sweep-fit", dir)
		if code != 1 || out == "" || !strings.Contains(stderr, "1 record(s) were neither ok nor info") {
			t.Errorf("%s: exit %d, stderr %q; want 1 with the table still printed", name, code, stderr)
		}
	}
	dir := writeRun(t, map[string]string{"round1/m.jsonl": good})
	if _, stderr, code := summarize1(t, "sweep-fit", dir); code != 0 {
		t.Errorf("clean sweep: exit %d, stderr %q", code, stderr)
	}
}

// Criterion 3: the retry rule of loadRounds holds in every reader that goes
// through it. A failed attempt after (or before) an ok record for the same key
// resolves to the ok record, so sweep-fit neither shows the error nor fails.
func TestSweepFitAppliesTheRetryRule(t *testing.T) {
	ok := `{"runtime":"torch-mps","row":"sweep_silu_n1","status":"ok","min_ms":1,"median_ms":1}` + "\n"
	er := `{"runtime":"torch-mps","row":"sweep_silu_n1","status":"error","detail":"OSError(28)"}` + "\n"
	for name, body := range map[string]string{"ok then error": ok + er, "error then ok": er + ok} {
		dir := writeRun(t, map[string]string{"round1/m.jsonl": body})
		out, stderr, code := summarize1(t, "sweep-fit", dir)
		if code != 0 || !strings.Contains(out, "| 1 | missing | missing | 1.000 / 1.000 (0%) |") || strings.Contains(out, "error") {
			t.Errorf("%s: exit %d, stderr %q; the ok record did not win:\n%s", name, code, stderr, out)
		}
	}
}

// Criterion 3: one malformed-line policy. Every reader of round files fails
// on a line that is not a JSON object and names file:line; none skips it. The
// unpaired-rows chart used to `continue` past it.
func TestMalformedLineNamesFileLineInEveryLoader(t *testing.T) {
	line := `{"runtime":"ojas-metal","row":"add","status":"ok","min_ms":1,"median_ms":1}` + "\n"
	files := map[string]string{
		"round1/metal-before.jsonl": line + "{not json}\n" + line,
		"round1/metal-after.jsonl":  line,
	}
	for _, cmd := range []string{"decode-ab", "sweep-fit"} {
		dir := writeRun(t, files)
		out, stderr, code := summarize1(t, cmd, dir)
		want := filepath.Join(dir, "round1", "metal-before.jsonl") + ":2:"
		if code != 1 || out != "" || !strings.Contains(stderr, want) {
			t.Errorf("%s: exit %d, stdout %q, stderr %q; want 1 and %q", cmd, code, out, stderr, want)
		}
	}
	dir := writeRun(t, files)
	var out, errb bytes.Buffer
	if code := runAggregate([]string{dir}, &out, &errb); code != 1 || !strings.Contains(errb.String(), filepath.Join(dir, "round1", "metal-before.jsonl")+":2:") {
		t.Errorf("aggregate: exit %d, stderr %q", code, errb.String())
	}

	pdir := writeRun(t, map[string]string{"f/s/round1.jsonl": line + "{not json}\n"})
	p := &plotter{res: pdir, files: map[string]string{}, log: io.Discard}
	err := p.jsonlUnpaired("f", "s")
	if want := filepath.Join(pdir, "f", "s", "round1.jsonl") + ":2:"; err == nil || !strings.Contains(err.Error(), want) {
		t.Errorf("jsonlUnpaired: error %v; want one naming %s", err, want)
	}
	empty := writeRun(t, map[string]string{"f/s/round1.jsonl": "\n"})
	p = &plotter{res: empty, files: map[string]string{}, log: io.Discard}
	if err := p.jsonlUnpaired("f", "s"); err == nil || !strings.Contains(err.Error(), "no records read from") {
		t.Errorf("jsonlUnpaired on an empty folder: error %v; want a refusal", err)
	}
}

// Criterion 3: a blank line is not a record, in every loader. decode-ab used
// to fail on one that ended a file.
func TestDecodeABSkipsBlankLines(t *testing.T) {
	dir := writeRun(t, map[string]string{
		"round1/metal-before.jsonl": `{"row":"gen_prefill_p32","status":"ok","median_ms":2}` + "\n\n",
		"round1/metal-after.jsonl":  `{"row":"gen_prefill_p32","status":"ok","median_ms":1}` + "\n\n",
	})
	out, stderr, code := summarize1(t, "decode-ab", dir)
	if code != 0 || !strings.Contains(out, "| metal | gen_prefill_p32 | 2.00 | 1.00 |") {
		t.Errorf("exit %d, stderr %q:\n%s", code, stderr, out)
	}
}

// Records that are all `_` rows (info, load, crash markers) hold no benchmark
// row: every reader refuses them as it refuses an empty input.
func TestAllUnderscoreRecordsAreRefused(t *testing.T) {
	load := `{"runtime":"ojas-metal","row":"_load","load":"1.0 2 3","status":"info"}` + "\n"
	full := writeRun(t, map[string]string{"round1/a.jsonl": okRow + okTorc})
	under := writeRun(t, map[string]string{"round1/a.jsonl": load})
	var out, errb bytes.Buffer
	for name, args := range map[string][]string{"aggregate": {under}, "cross-run first": {under, full}, "cross-run second": {full, under}} {
		out.Reset()
		errb.Reset()
		if code := runAggregate(args, &out, &errb); code != 1 || out.String() != "" || !strings.Contains(errb.String(), "no benchmark rows read from "+under) {
			t.Errorf("%s: exit %d, stdout %q, stderr %q", name, code, out.String(), errb.String())
		}
	}
	dec := writeRun(t, map[string]string{"round1/metal-before.jsonl": load, "round1/metal-after.jsonl": load})
	for cmd, dir := range map[string]string{"sweep-fit": under, "decode-ab": dec} {
		o, stderr, code := summarize1(t, cmd, dir)
		if code != 1 || o != "" || !strings.Contains(stderr, "no benchmark rows read from") {
			t.Errorf("%s: exit %d, stdout %q, stderr %q", cmd, code, o, stderr)
		}
	}
	// A sweep-fit input whose only rows are info records about a row.
	forOnly := writeRun(t, map[string]string{"round1/a.jsonl": `{"runtime":"ojas-metal","row":"sweep_silu_n1","for":"zz","status":"info"}` + "\n"})
	if o, stderr, code := summarize1(t, "sweep-fit", forOnly); code != 1 || o != "" || !strings.Contains(stderr, "no benchmark rows") {
		t.Errorf("sweep-fit for-only: exit %d, stdout %q, stderr %q", code, o, stderr)
	}
	// Unpaired rows: every record is an error, a `_` row, or lacks min_ms.
	body := `{"runtime":"a","row":"x","status":"error"}` + "\n" + load + `{"runtime":"a","row":"y","status":"ok"}` + "\n"
	pdir := writeRun(t, map[string]string{"f/s/round1.jsonl": body})
	p := &plotter{res: pdir, files: map[string]string{}, log: io.Discard}
	if err := p.jsonlUnpaired("f", "s"); err == nil || !strings.Contains(err.Error(), "no benchmark rows read from") {
		t.Errorf("jsonlUnpaired: error %v; want a refusal", err)
	}
}

// sweep-fit reads the row from the record: an info record about a row (`for`)
// is not a sweep row and must not be parsed as one.
func TestSweepFitIgnoresForRecords(t *testing.T) {
	body := `{"runtime":"ojas-metal","row":"sweep_silu_n1","for":"zz","status":"ok","min_ms":1,"median_ms":1}` + "\n" +
		`{"runtime":"ojas-metal","row":"sweep_silu_n1000","status":"ok","min_ms":2,"median_ms":2}` + "\n"
	dir := writeRun(t, map[string]string{"round1/m.jsonl": body})
	out, stderr, code := summarize1(t, "sweep-fit", dir)
	if code != 0 || !strings.Contains(out, "| 1000 | 2.000 / 2.000 (0%) |") {
		t.Errorf("exit %d, stderr %q:\n%s", code, stderr, out)
	}
}

// A misnamed round directory or lane file is refused whether or not it holds
// records.
func TestMisnamedFilesAreRefusedWhenEmpty(t *testing.T) {
	good := map[string]string{"round1/a.jsonl": okRow + okTorc, "roundx/a.jsonl": "\n"}
	dir := writeRun(t, good)
	var out, errb bytes.Buffer
	if code := runAggregate([]string{dir}, &out, &errb); code != 1 || !strings.Contains(errb.String(), `round directory "roundx"`) {
		t.Errorf("aggregate: exit %d, stderr %q", code, errb.String())
	}
	sw := writeRun(t, map[string]string{"round1/a.jsonl": `{"runtime":"ojas-metal","row":"sweep_silu_n1","status":"ok","min_ms":1,"median_ms":1}` + "\n", "roundx/a.jsonl": ""})
	if o, stderr, code := summarize1(t, "sweep-fit", sw); code != 1 || o != "" || !strings.Contains(stderr, `round directory "roundx"`) {
		t.Errorf("sweep-fit: exit %d, stdout %q, stderr %q", code, o, stderr)
	}
	dec := writeRun(t, map[string]string{
		"round1/metal-before.jsonl": `{"row":"gen_prefill_p32","status":"ok","median_ms":2}` + "\n",
		"round1/metal-after.jsonl":  `{"row":"gen_prefill_p32","status":"ok","median_ms":1}` + "\n",
		"round1/notes.jsonl":        "",
	})
	if o, stderr, code := summarize1(t, "decode-ab", dec); code != 1 || o != "" || !strings.Contains(stderr, "is not <lane>-<side>.jsonl") {
		t.Errorf("decode-ab empty misnamed file: exit %d, stdout %q, stderr %q", code, o, stderr)
	}
	decRound := writeRun(t, map[string]string{
		"round1/metal-before.jsonl": `{"row":"gen_prefill_p32","status":"ok","median_ms":2}` + "\n",
		"roundx/metal-after.jsonl":  "",
	})
	if o, stderr, code := summarize1(t, "decode-ab", decRound); code != 1 || o != "" || !strings.Contains(stderr, `round directory "roundx"`) {
		t.Errorf("decode-ab empty misnamed round: exit %d, stdout %q, stderr %q", code, o, stderr)
	}
}

// The retry note names no subcommand: sweep-fit reads through the same loader.
func TestRetryNoteHasNoSubcommandPrefix(t *testing.T) {
	dir := writeRun(t, map[string]string{"round1/torch-mps.jsonl": retryOjas + retryTorch + retryErr})
	var warn bytes.Buffer
	if _, err := loadRounds(dir, &warn); err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(warn.String(), "retried torch-mps/add in round 1") {
		t.Errorf("note %q", warn.String())
	}
}

// load.jsonl goes through the same reader: a blank line is not a record.
func TestLoadJSONLSkipsBlankLines(t *testing.T) {
	dir := writeRun(t, map[string]string{
		"round1/a.jsonl": okRow + okTorc,
		"load.jsonl":     `{"round":1,"lane":"metal","when":"start","time":"08:00","load":"1.0","gpu_util_pct":12}` + "\n\n",
	})
	var out, errb bytes.Buffer
	if code := runAggregate([]string{dir}, &out, &errb); code != 0 || !strings.Contains(out.String(), "| 1 | metal | start | 08:00 | 1.0 | 12 |") {
		t.Errorf("exit %d, stderr %q:\n%s", code, errb.String(), out.String())
	}
}

func TestAggregateStrictPassesCleanRun(t *testing.T) {
	dir := writeRun(t, map[string]string{
		"round1/ojas-metal.jsonl": `{"runtime":"ojas-metal","row":"block_fwd_bwd","status":"ok","min_ms":10.0,"median_ms":10.2,"parity_max_abs":1e-5,"parity_rel":2e-6,"tol":1e-3}` + "\n",
		"round1/torch-mps.jsonl":  `{"runtime":"torch-mps","row":"block_fwd_bwd","status":"ok","min_ms":12.0,"median_ms":12.4}` + "\n",
		"round2/ojas-metal.jsonl": `{"runtime":"ojas-metal","row":"block_fwd_bwd","status":"ok","min_ms":10.1,"median_ms":10.5,"parity_max_abs":1e-5,"parity_rel":2e-6,"tol":1e-3}` + "\n",
		"round2/torch-mps.jsonl":  `{"runtime":"torch-mps","row":"block_fwd_bwd","status":"ok","min_ms":12.2,"median_ms":12.8}` + "\n",
	})
	var out, errb bytes.Buffer
	if code := runAggregate([]string{"-strict", dir}, &out, &errb); code != 0 {
		t.Fatalf("strict clean run: exit %d, stderr %q\nstdout:\n%s", code, errb.String(), out.String())
	}
	if !strings.Contains(out.String(), "| block_fwd_bwd |") || strings.Contains(out.String(), "noisy - not quoted") {
		t.Errorf("unexpected summary:\n%s", out.String())
	}
}

func TestAggregateStrictFailsOnNoisySpread(t *testing.T) {
	// ojas medians 10.0 and 11.5 -> 15% spread (> 10%).
	dir := writeRun(t, map[string]string{
		"round1/ojas-metal.jsonl": `{"runtime":"ojas-metal","row":"adamw_full","status":"ok","min_ms":9.8,"median_ms":10.0,"parity_max_abs":1e-6,"parity_rel":1e-6,"tol":1e-3}` + "\n",
		"round1/torch-mps.jsonl":  `{"runtime":"torch-mps","row":"adamw_full","status":"ok","min_ms":15.0,"median_ms":15.2}` + "\n",
		"round2/ojas-metal.jsonl": `{"runtime":"ojas-metal","row":"adamw_full","status":"ok","min_ms":11.0,"median_ms":11.5,"parity_max_abs":1e-6,"parity_rel":1e-6,"tol":1e-3}` + "\n",
		"round2/torch-mps.jsonl":  `{"runtime":"torch-mps","row":"adamw_full","status":"ok","min_ms":15.1,"median_ms":15.3}` + "\n",
	})
	var out, errb bytes.Buffer
	if code := runAggregate([]string{dir}, &out, &errb); code != 0 {
		t.Fatalf("non-strict noisy run: exit %d, stderr %q; want 0", code, errb.String())
	}
	out.Reset()
	errb.Reset()
	code := runAggregate([]string{"-strict", dir}, &out, &errb)
	if code != 1 || !strings.Contains(errb.String(), "exceeded 10% spread") || !strings.Contains(out.String(), "noisy - not quoted") {
		t.Errorf("strict noisy run: exit %d, stderr %q\nstdout:\n%s", code, errb.String(), out.String())
	}
}

func TestAggregateStrictFailsOnParityFailure(t *testing.T) {
	// Case 1: explicit parity_fail status.
	dirFail := writeRun(t, map[string]string{
		"round1/ojas-metal.jsonl": `{"runtime":"ojas-metal","row":"sdpa_bwd_d64","status":"parity_fail","parity_max_abs":0.5,"parity_rel":0.05,"tol":1e-3}` + "\n",
		"round1/torch-mps.jsonl":  `{"runtime":"torch-mps","row":"sdpa_bwd_d64","status":"ok","min_ms":5.0,"median_ms":5.1}` + "\n",
	})
	var out, errb bytes.Buffer
	code := runAggregate([]string{"-strict", dirFail}, &out, &errb)
	if code != 1 || !strings.Contains(errb.String(), "failed parity") {
		t.Errorf("strict parity_fail: exit %d, stderr %q", code, errb.String())
	}

	// Case 2: status ok but parity_rel > tol.
	dirTol := writeRun(t, map[string]string{
		"round1/ojas-metal.jsonl": `{"runtime":"ojas-metal","row":"sdpa_bwd_d64","status":"ok","min_ms":3.0,"median_ms":3.1,"parity_max_abs":0.1,"parity_rel":2e-3,"tol":1e-3}` + "\n",
		"round1/torch-mps.jsonl":  `{"runtime":"torch-mps","row":"sdpa_bwd_d64","status":"ok","min_ms":5.0,"median_ms":5.1}` + "\n",
	})
	out.Reset()
	errb.Reset()
	code = runAggregate([]string{"-strict", dirTol}, &out, &errb)
	if code != 1 || !strings.Contains(errb.String(), "failed parity") {
		t.Errorf("strict parity_rel > tol: exit %d, stderr %q", code, errb.String())
	}
}

func TestAggregateStrictFailsOnMissingLaneJSONL(t *testing.T) {
	// Case 1: combined file round1/a.jsonl lacks round1/ojas-metal.jsonl and round1/torch-mps.jsonl.
	combined := writeRun(t, map[string]string{
		"round1/a.jsonl": okRow + okTorc,
	})
	var out, errb bytes.Buffer
	code := runAggregate([]string{"-strict", combined}, &out, &errb)
	if code != 1 || !strings.Contains(errb.String(), "missing round*/<lane>.jsonl records") {
		t.Errorf("strict missing per-lane jsonl: exit %d, stderr %q", code, errb.String())
	}

	// Case 2: empty round2/ directory alongside complete round1/.
	emptyRound := writeRun(t, map[string]string{
		"round1/ojas-metal.jsonl": okRow,
		"round1/torch-mps.jsonl":  okTorc,
	})
	if err := os.MkdirAll(filepath.Join(emptyRound, "round2"), 0o755); err != nil {
		t.Fatal(err)
	}
	out.Reset()
	errb.Reset()
	code = runAggregate([]string{"-strict", emptyRound}, &out, &errb)
	if code != 1 || !strings.Contains(errb.String(), "round2/ojas-metal.jsonl") || !strings.Contains(errb.String(), "round2/torch-mps.jsonl") {
		t.Errorf("strict empty round2 dir: exit %d, stderr %q", code, errb.String())
	}

	// Case 3: folder with only README/summary and no round*/<lane>.jsonl at all.
	noLogs := writeRun(t, map[string]string{
		"README.md": "summary table only, no raw jsonl\n",
	})
	out.Reset()
	errb.Reset()
	code = runAggregate([]string{"-strict", noLogs}, &out, &errb)
	if code != 1 || !strings.Contains(errb.String(), "no records read from") {
		t.Errorf("strict no round jsonl files: exit %d, stderr %q", code, errb.String())
	}
}

// The committed charts and page are what the committed results produce.
func TestCommittedPlotsAreCurrent(t *testing.T) {
	root := filepath.Join("..", "..")
	if _, err := os.Stat(filepath.Join(root, "bench", "results")); err != nil {
		t.Skip("not run from scripts/benchreport inside the repository")
	}
	var out, errb bytes.Buffer
	if code := runPlots(root, true, &out, &errb); code != 0 {
		t.Fatalf("plots -check exit %d:\n%s", code, errb.String())
	}
}

func TestSVGMarkerShapes(t *testing.T) {
	seen := map[string]int{}
	wantTags := []string{"<circle ", "<rect ", "<polygon ", "<polygon ", "<polygon ", "<path ", "<path ", "<circle "}
	for i := 0; i < 8; i++ {
		m := svgMarker(i, 50, 50, 4.2, palette[i])
		if !strings.HasPrefix(m, wantTags[i]) {
			t.Errorf("marker %d: got %q, want prefix %q", i, m, wantTags[i])
		}
		// Normalize color to verify geometry is unique across all 8 shapes.
		geom := strings.ReplaceAll(m, palette[i], "#000000")
		if prev, dup := seen[geom]; dup {
			t.Errorf("marker %d has duplicate geometry with marker %d: %s", i, prev, geom)
		}
		seen[geom] = i
		// Wrap in an SVG and verify it parses and passes contrast audit.
		svg := `<svg xmlns="http://www.w3.org/2000/svg"><rect width="100%" height="100%" fill="#fff"/>` + m + `</svg>`
		if vs := auditSVGContrast(svg); len(vs) > 0 {
			t.Errorf("marker %d failed contrast audit: %v", i, vs)
		}
	}
	// Index wraps modulo 8.
	if svgMarker(0, 10, 20, 4.2, blue) != svgMarker(8, 10, 20, 4.2, blue) {
		t.Error("svgMarker did not wrap modulo 8")
	}
}

func TestLineChartDashPatternsAndLegend(t *testing.T) {
	u := func(f float64) *float64 { return &f }
	var ser []lineSeries
	for i, c := range palette {
		ser = append(ser, lineSeries{
			name:  fmt.Sprintf("s%d", i),
			color: c,
			pts:   []pt{{u(1), u(float64(i + 1))}, {u(2), u(float64(i + 2))}},
		})
	}
	svg, ok, err := lineChart(ser, "Dash Test", "all 8 series", "x", "y", false, false)
	if err != nil || !ok {
		t.Fatalf("lineChart failed: ok=%v err=%v", ok, err)
	}
	if vs := auditSVGContrast(svg); len(vs) > 0 {
		t.Fatalf("lineChart failed contrast audit: %v", vs)
	}
	for i, p := range dashPatterns {
		if p == "" {
			if strings.Contains(svg, fmt.Sprintf(`stroke="%s" stroke-width="2" stroke-dasharray=`, palette[i])) {
				t.Errorf("series %d should be solid without stroke-dasharray", i)
			}
			continue
		}
		wantAttr := fmt.Sprintf(`stroke="%s" stroke-width="2" stroke-dasharray="%s"`, palette[i], p)
		if count := strings.Count(svg, wantAttr); count != 2 {
			t.Errorf("series %d: expected %q twice (path + legend line), got %d", i, wantAttr, count)
		}
	}
}

func TestRatioChartParityBandCues(t *testing.T) {
	rows := []ratioRow{
		{name: "faster", v: 0.7},
		{name: "neutral", v: 1.03},
		{name: "slower", v: 1.4},
	}
	svg, ok := ratioChart(rows, "Parity", "sub", 1.1)
	if !ok {
		t.Fatal("ratioChart returned ok=false")
	}
	if !strings.Contains(svg, `fill="#f2f4f7"`) {
		t.Error("missing #f2f4f7 parity band fill")
	}
	if count := strings.Count(svg, `stroke="#687078" stroke-width="1" stroke-dasharray="4,3"`); count != 2 {
		t.Errorf("expected 2 dashed parity boundary lines, got %d", count)
	}
	if !strings.Contains(svg, ">-10%</text>") || !strings.Contains(svg, ">+10%</text>") {
		t.Error("missing -10% / +10% parity band labels")
	}
	if !strings.Contains(svg, `fill="#687078"`) {
		t.Error("neutral bar did not use #687078")
	}
	if vs := auditSVGContrast(svg); len(vs) > 0 {
		t.Errorf("ratioChart failed contrast audit: %v", vs)
	}
}

func TestContrastRatioAndAuditSVGContrast(t *testing.T) {
	checks := []struct {
		fg, bg string
		min    float64
	}{
		{grey, "#ffffff", 5.0},
		{grey, parityBandFill, 4.5},
		{orange, "#ffffff", 4.3},
		{palette[6], "#ffffff", 4.9},
		{palette[7], "#ffffff", 4.9},
	}
	for _, tc := range checks {
		got, ok := contrastRatio(tc.fg, tc.bg)
		if !ok || got < tc.min {
			t.Errorf("contrastRatio(%s, %s) = %.2f (ok=%v), want >= %.2f", tc.fg, tc.bg, got, ok, tc.min)
		}
	}
	for i, c := range palette {
		for _, bg := range []string{"#ffffff", parityBandFill} {
			if r, ok := contrastRatio(c, bg); !ok || r < 3.0 {
				t.Errorf("palette[%d] %s against %s = %.2f:1, want >= 3.0:1", i, c, bg, r)
			}
		}
	}

	// Failing primitives: low-contrast rect, circle, path, polygon, old #eee band, hollow bar, and band-only failure.
	badCases := []struct {
		name string
		svg  string
	}{
		{
			"low-contrast rect",
			`<svg xmlns="http://www.w3.org/2000/svg"><rect width="100%" height="100%" fill="#fff"/><rect x="10" y="10" width="20" height="10" fill="#9aa0a6"/></svg>`,
		},
		{
			"low-contrast circle",
			`<svg xmlns="http://www.w3.org/2000/svg"><rect width="100%" height="100%" fill="#fff"/><circle cx="10" cy="10" r="4" fill="#17becf"/></svg>`,
		},
		{
			"low-contrast path",
			`<svg xmlns="http://www.w3.org/2000/svg"><rect width="100%" height="100%" fill="#fff"/><path d="M0,0 L10,10" fill="none" stroke="#e08e2b" stroke-width="2"/></svg>`,
		},
		{
			"low-contrast polygon",
			`<svg xmlns="http://www.w3.org/2000/svg"><rect width="100%" height="100%" fill="#fff"/><polygon points="0,0 10,0 5,10" fill="#bcbd22"/></svg>`,
		},
		{
			"old #eee parity band",
			`<svg xmlns="http://www.w3.org/2000/svg"><rect width="100%" height="100%" fill="#fff"/><rect x="50" y="10" width="20" height="80" fill="#eee"/></svg>`,
		},
		{
			"hollow bar with low-contrast stroke",
			`<svg xmlns="http://www.w3.org/2000/svg"><rect width="100%" height="100%" fill="#fff"/><rect x="10" y="10" width="20" height="10" fill="#fff" stroke="#9aa0a6" stroke-width="1.4"/></svg>`,
		},
		{
			"passes #fff (3.03:1) but fails #f2f4f7 (2.75:1) in ratioChart",
			`<svg xmlns="http://www.w3.org/2000/svg"><rect width="100%" height="100%" fill="#fff"/><rect x="50" y="10" width="20" height="80" fill="#f2f4f7"/><rect x="52" y="20" width="10" height="10" fill="#949494"/></svg>`,
		},
		{
			"malformed XML",
			`<svg><rect`,
		},
	}
	for _, tc := range badCases {
		if vs := auditSVGContrast(tc.svg); len(vs) == 0 {
			t.Errorf("%s: expected contrast/parse failure, got none", tc.name)
		}
	}
}

// Every graphical series, verdict, and parity band border color must meet
// WCAG 2.2 SC 1.4.11 Non-text Contrast (>= 3.0:1) against both the white
// canvas (#ffffff) and the parity band fill (#f2f4f7).
func TestChartPaletteContrast(t *testing.T) {
	type colorCheck struct {
		name, hex string
	}
	var checks []colorCheck
	for i, c := range palette {
		checks = append(checks, colorCheck{fmt.Sprintf("palette[%d]", i), c})
	}
	checks = append(checks,
		colorCheck{"verdictColor(faster)", verdictColor(0.5, band)},
		colorCheck{"verdictColor(parity)", verdictColor(1.0, band)},
		colorCheck{"verdictColor(slower)", verdictColor(2.0, band)},
		colorCheck{"parityBandBorder", parityBandBorder},
	)
	backgrounds := []string{"#ffffff", parityBandFill}
	const minContrast = 3.0
	for _, chk := range checks {
		for _, bg := range backgrounds {
			ratio, ok := contrastRatio(chk.hex, bg)
			if !ok {
				t.Fatalf("%s (%s) vs %s: invalid hex color", chk.name, chk.hex, bg)
			}
			if ratio < minContrast {
				t.Errorf("%s (%s) contrast against %s is %.2f:1, want >= %.1f:1", chk.name, chk.hex, bg, ratio, minContrast)
			}
		}
	}
}

// Code below was printed by a throwaway Python script that ran bench/aggregate.py
// and bench/plotlib.py (the oracle) before they were removed.

var fixtureRun = map[string]string{
	"round1/metal.jsonl": "{\"runtime\":\"ojas-metal\",\"row\":\"_device\",\"status\":\"info\"}\n{\"runtime\":\"ojas-metal\",\"row\":\"add\",\"status\":\"ok\",\"min_ms\":1.5,\"median_ms\":2,\"parity_max_abs\":1e-6,\"parity_rel\":2.5e-7}\n{\"runtime\":\"ojas-metal\",\"row\":\"_load\",\"for\":\"add\",\"when\":\"before\",\"load\":\"3.10, 4.00 5.00\",\"gpu_util_pct\":45}\n{\"runtime\":\"ojas-metal\",\"row\":\"mm\",\"status\":\"refused\",\"detail\":\"too big\"}\n{\"runtime\":\"ojas-metal\",\"row\":\"gen_prefill_p8\",\"status\":\"ok\",\"min_ms\":3,\"median_ms\":4.0}\n{\"runtime\":\"ojas-metal\",\"row\":\"gen_greedy_p8_n5\",\"status\":\"ok\",\"min_ms\":10,\"median_ms\":12.5}\n{\"runtime\":\"ojas-metal\",\"row\":\"_gen_traffic\",\"for\":\"gen_greedy_p8_n5\",\"status\":\"info\",\"step_uploads\":2,\"step_upload_bytes\":64,\"step_readback_bytes\":4.0}\n{\"runtime\":\"ojas-metal\",\"row\":\"_gen_ids\",\"for\":\"gen_greedy_p8_n5\",\"status\":\"info\",\"ids_equal\":4,\"of\":4,\"common_prefix\":4}\n\n",
	"round1/torch.jsonl": "{\"runtime\":\"torch-mps\",\"row\":\"add\",\"status\":\"ok\",\"min_ms\":3.0,\"median_ms\":3.5}\n{\"runtime\":\"torch-mps\",\"row\":\"add_bf16\",\"status\":\"ok\",\"min_ms\":2.0,\"median_ms\":2.5}\n{\"runtime\":\"torch-mps\",\"row\":\"mm\",\"status\":\"ok\",\"min_ms\":20,\"median_ms\":22}\n{\"runtime\":\"torch-mps\",\"row\":\"only_torch\",\"status\":\"ok\",\"min_ms\":1,\"median_ms\":1}\n{\"runtime\":\"torch-mps\",\"row\":\"gen_prefill_p8\",\"status\":\"ok\",\"min_ms\":2,\"median_ms\":2.5}\n{\"runtime\":\"torch-mps\",\"row\":\"gen_greedy_p8_n5\",\"status\":\"ok\",\"min_ms\":8,\"median_ms\":9.0}\n",
	"round2/metal.jsonl": "{\"runtime\":\"ojas-metal\",\"row\":\"add\",\"status\":\"ok\",\"min_ms\":1.4,\"median_ms\":2.6}\r\n{\"runtime\":\"ojas-metal\",\"row\":\"_process\",\"status\":\"crash\",\"exit\":139}\r\n{\"runtime\":\"ojas-metal\",\"row\":\"_load\",\"for\":\"add\",\"when\":\"after\",\"load\":\"bad\",\"gpu_util_pct\":50.5}\r\n{\"runtime\":\"ojas-metal\",\"row\":\"gen_prefill_p8\",\"status\":\"ok\",\"min_ms\":3.2,\"median_ms\":4.4}\r\n{\"runtime\":\"ojas-metal\",\"row\":\"gen_greedy_p8_n5\",\"status\":\"ok\",\"min_ms\":11,\"median_ms\":13}\r\n{\"runtime\":\"ojas-metal\",\"row\":\"_gen_readback\",\"for\":\"vocab\",\"status\":\"info\",\"bytes\":1024,\"to_host_us\":3.5,\"read_bytes_us\":1.25,\"decode_pass_us\":2.25,\"iters\":50}\r\n",
	"round2/torch.jsonl": "{\"runtime\":\"torch-mps\",\"row\":\"add\",\"status\":\"ok\",\"min_ms\":3.1,\"median_ms\":3.4}\n{\"runtime\":\"torch-mps\",\"row\":\"add_bf16\",\"status\":\"failed\",\"detail\":\"bf16 unsupported\"}\n{\"runtime\":\"torch-mps\",\"row\":\"mm\",\"status\":\"ok\",\"min_ms\":21,\"median_ms\":23}\n{\"runtime\":\"torch-mps\",\"row\":\"gen_prefill_p8\",\"status\":\"ok\",\"min_ms\":2.1,\"median_ms\":2.6}\n{\"runtime\":\"torch-mps\",\"row\":\"gen_greedy_p8_n5\",\"status\":\"ok\",\"min_ms\":8.5,\"median_ms\":9.5}\n",
	"env.txt":            "macOS 27\r\nrustc 1.97\n\n",
	"load.jsonl":         "{\"round\":1,\"lane\":\"metal\",\"when\":\"start\",\"time\":\"08:00\",\"load\":\"1.0 2.0 3.0\",\"gpu_util_pct\":12}\n{\"round\":2,\"lane\":\"torch\",\"when\":\"end\",\"time\":\"08:05\",\"load\":\"1.5 2.0 3.0\",\"gpu_util_pct\":12.0}\n",
}

const wantAggregate = "# Paired GPU-vs-torch summary: RUN\n\n2 rounds. ratio = torch median / ojas median per round (> 1: ojas faster). Spread = max/min of that side's per-round medians.\n\n```\nmacOS 27\nrustc 1.97\n```\n\n### ojas-metal vs torch-mps\n\n| row | ojas min / median ms | torch min / median ms | median ratio [min-max] | spread ojas / torch | flag | parity max abs (rel) |\n| :-- | --: | --: | :-- | :-- | :-- | :-- |\n| add | 1.400 / 2.300 | 3.000 / 3.450 | 1.53x [1.31-1.75] | 30% / 3% | noisy - not quoted | 1.00e-06 (2.5e-07) |\n| add vs add_bf16 | 1.500 / 2.000 | 2.000 / 2.500 | 1.25x [1.25-1.25] | 0% / 0% | partial (1 rounds): r2 torch: failed bf16 unsupported | 1.00e-06 (2.5e-07) |\n| mm | - | - | - | - | **r1 ojas refused: too big; r2 ojas: crash exit 139** | - |\n| gen_prefill_p8 | 3.000 / 4.200 | 2.000 / 2.550 | 0.61x [0.59-0.62] | 10% / 4% | noisy - not quoted | - |\n| gen_greedy_p8_n5 | 10.00 / 12.75 | 8.000 / 9.250 | 0.73x [0.72-0.73] | 4% / 6% |  | - |\n| only_torch | - | - | - | - | **NO DATA: row absent from ojas-metal** | - |\n\n### Ranked: where ojas is slowest relative to torch (lowest ratio first)\n\n| rank | backend | row | median ratio [min-max] | ojas median ms | torch median ms | flag |\n| --: | :-- | :-- | :-- | --: | --: | :-- |\n| 1 | ojas-metal | gen_prefill_p8 | 0.61x [0.59-0.62] | 4.200 | 2.550 | noisy |\n| 2 | ojas-metal | gen_greedy_p8_n5 | 0.73x [0.72-0.73] | 12.75 | 9.250 |  |\n| 3 | ojas-metal | add vs add_bf16 | 1.25x [1.25-1.25] | 2.000 | 2.500 |  |\n| 4 | ojas-metal | add | 1.53x [1.31-1.75] | 2.300 | 3.450 | noisy |\n\n### Machine load around each runtime block\n\n| round | lane | when | time | load avg (1, 5, 15 min) | GPU Device Utilization % |\n| --: | :-- | :-- | :-- | :-- | --: |\n| 1 | metal | start | 08:00 | 1.0 2.0 3.0 | 12 |\n| 2 | torch | end | 08:05 | 1.5 2.0 3.0 | 12.0 |\n\n### Decode (gen_ rows)\n\nPer-token ms = (decode median - prefill median) / (N - 1), median over rounds, each decode row against its model's prefill row. Traffic is per decode step, from DeviceDecoder's counters (uploads / bytes up / bytes read back).\n\n| runtime | row | prefill median ms | decode ms / token | tokens / s | rounds | step traffic | greedy ids equal to torch |\n| :-- | :-- | --: | --: | --: | --: | :-- | :-- |\n| torch-mps | gen_greedy_p8_n5 | 2.550 | 1.675 | 597.0 | 2 | - | - |\n| ojas-metal | gen_greedy_p8_n5 | 4.200 | 2.138 | 467.8 | 2 | 2 / 64 B / 4 B | 4/4 (prefix 4) |\n\nReading one `[1, vocab]` logit row back (last round, min of `iters`): `Tensor::to_host` against `DeviceBuffer::read_bytes` alone; the difference is the transient decode pass a read into a caller's buffer would save.\n\n| runtime | bytes | to_host us | read_bytes us | decode pass us | iters |\n| :-- | --: | --: | --: | --: | --: |\n| ojas-metal | 1024 | 3.50 | 1.25 | 2.25 | 50 |\n\n### Load recorded before and after every row\n\n| round | lane | samples | 1-min load min-max | GPU util % min / median / max |\n| --: | :-- | --: | :-- | :-- |\n| 1 | metal | 1 | 3.1-3.1 | 45 / 45 / 45 |\n| 2 | metal | 0 | - | 50.5 / 50 / 50.5 |\n"

const wantRatioSVG = "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"920\" height=\"214\" viewBox=\"0 0 920 214\" font-family=\"Helvetica,Arial,sans-serif\" font-size=\"12\">\n<rect width=\"100%\" height=\"100%\" fill=\"#fff\"/>\n<text x=\"16\" y=\"24\" font-size=\"15\" font-weight=\"bold\" fill=\"#111\">Ratio &amp; &lt;title&gt;</text>\n<text x=\"16\" y=\"44\" fill=\"#555\">sub</text>\n<text x=\"16\" y=\"62\" fill=\"#555\">Lower is faster. Grey band = within 10%. Hollow bar = run marked noisy. Whisker = per-round min..max.</text>\n<rect x=\"552.4\" y=\"78\" width=\"33.9\" height=\"86\" fill=\"#f2f4f7\"/>\n<line x1=\"552.4\" x2=\"552.4\" y1=\"78\" y2=\"164\" stroke=\"#687078\" stroke-width=\"1\" stroke-dasharray=\"4,3\"/>\n<line x1=\"586.3\" x2=\"586.3\" y1=\"78\" y2=\"164\" stroke=\"#687078\" stroke-width=\"1\" stroke-dasharray=\"4,3\"/>\n<text x=\"549.4\" y=\"75\" text-anchor=\"end\" font-size=\"10\" fill=\"#444\">-10%</text>\n<text x=\"589.3\" y=\"75\" text-anchor=\"start\" font-size=\"10\" fill=\"#444\">+10%</text>\n<line x1=\"446.0\" x2=\"446.0\" y1=\"78\" y2=\"164\" stroke=\"#ddd\" stroke-width=\"1\"/>\n<text x=\"446.0\" y=\"180\" text-anchor=\"middle\" fill=\"#444\">0.5x</text>\n<line x1=\"569.3\" x2=\"569.3\" y1=\"78\" y2=\"164\" stroke=\"#222\" stroke-width=\"1.5\"/>\n<text x=\"569.3\" y=\"180\" text-anchor=\"middle\" fill=\"#444\">1x</text>\n<line x1=\"692.6\" x2=\"692.6\" y1=\"78\" y2=\"164\" stroke=\"#ddd\" stroke-width=\"1\"/>\n<text x=\"692.6\" y=\"180\" text-anchor=\"middle\" fill=\"#444\">2x</text>\n<line x1=\"855.6\" x2=\"855.6\" y1=\"78\" y2=\"164\" stroke=\"#ddd\" stroke-width=\"1\"/>\n<text x=\"855.6\" y=\"180\" text-anchor=\"middle\" fill=\"#444\">5x</text>\n<text x=\"292\" y=\"98\" text-anchor=\"end\" fill=\"#222\">fast row with a long name that runs past forty</text>\n<rect x=\"415.0\" y=\"87\" width=\"154.3\" height=\"13\" fill=\"#2a9d8f\"/>\n<line x1=\"406.3\" x2=\"446.0\" y1=\"93.5\" y2=\"93.5\" stroke=\"#222\" stroke-width=\"1\"/>\n<line x1=\"406.3\" x2=\"406.3\" y1=\"90.5\" y2=\"96.5\" stroke=\"#222\" stroke-width=\"1\"/>\n<line x1=\"446.0\" x2=\"446.0\" y1=\"90.5\" y2=\"96.5\" stroke=\"#222\" stroke-width=\"1\"/>\n<circle cx=\"427.3\" cy=\"93.5\" r=\"3.2\" fill=\"#fff\" stroke=\"#222\" stroke-width=\"1.2\"/>\n<text x=\"401.3\" y=\"98\" text-anchor=\"end\" fill=\"#333\">0.42</text>\n<text x=\"292\" y=\"118\" text-anchor=\"end\" fill=\"#222\">slow &amp; &lt;noisy&gt;</text>\n<rect x=\"569.3\" y=\"107\" width=\"212.4\" height=\"13\" fill=\"#fff\" stroke=\"#d1495b\" stroke-width=\"1.4\"/>\n<line x1=\"758.7\" x2=\"820.3\" y1=\"113.5\" y2=\"113.5\" stroke=\"#222\" stroke-width=\"1\"/>\n<line x1=\"758.7\" x2=\"758.7\" y1=\"110.5\" y2=\"116.5\" stroke=\"#222\" stroke-width=\"1\"/>\n<line x1=\"820.3\" x2=\"820.3\" y1=\"110.5\" y2=\"116.5\" stroke=\"#222\" stroke-width=\"1\"/>\n<circle cx=\"776.2\" cy=\"113.5\" r=\"3.2\" fill=\"#fff\" stroke=\"#222\" stroke-width=\"1.2\"/>\n<text x=\"825.3\" y=\"118\" text-anchor=\"start\" fill=\"#333\">3.30</text>\n<text x=\"292\" y=\"138\" text-anchor=\"end\" fill=\"#222\">parity</text>\n<rect x=\"569.3\" y=\"127\" width=\"3.5\" height=\"13\" fill=\"#687078\"/>\n<text x=\"577.8\" y=\"138\" text-anchor=\"start\" fill=\"#333\">1.02</text>\n<text x=\"292\" y=\"158\" text-anchor=\"end\" fill=\"#222\">tiny</text>\n<rect x=\"569.3\" y=\"147\" width=\"1.0\" height=\"13\" fill=\"#123456\"/>\n<text x=\"564.3\" y=\"158\" text-anchor=\"end\" fill=\"#333\">1.00</text>\n</svg>"

const wantGroupedSVG = "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"890\" height=\"284\" viewBox=\"0 0 890 284\" font-family=\"Helvetica,Arial,sans-serif\" font-size=\"12\">\n<rect width=\"100%\" height=\"100%\" fill=\"#fff\"/>\n<text x=\"16\" y=\"24\" font-size=\"15\" font-weight=\"bold\" fill=\"#111\">Grouped</text>\n<text x=\"16\" y=\"44\" fill=\"#555\">values</text>\n<circle cx=\"22.0\" cy=\"60.0\" r=\"4.5\" fill=\"#3d6fb6\"/><text x=\"33\" y=\"64\" fill=\"#333\">alpha series</text>\n<rect x=\"137.0\" y=\"56.2\" width=\"7.6\" height=\"7.6\" fill=\"#b8640b\"/><text x=\"151.8\" y=\"64\" fill=\"#333\">beta series name</text>\n<polygon points=\"285.2,55.5 289.7,60.0 285.2,64.5 280.7,60.0\" fill=\"#2a9d8f\"/><text x=\"296.20000000000005\" y=\"64\" fill=\"#333\">gamma µs</text>\n<polygon points=\"378.4,55.5 382.7,63.8 374.1,63.8\" fill=\"#d1495b\"/><text x=\"389.40000000000003\" y=\"64\" fill=\"#333\">delta delta delta delta</text>\n<polygon points=\"563.3,56.2 571.9,56.2 567.6,64.5\" fill=\"#7b5ea7\"/><text x=\"578.6\" y=\"64\" fill=\"#333\">epsilon</text>\n<path d=\"M650.9,56.5 L657.9,63.5 M650.9,63.5 L657.9,56.5\" fill=\"none\" stroke=\"#8c564b\" stroke-width=\"1.8\" stroke-linecap=\"round\"/><text x=\"665.4000000000001\" y=\"64\" fill=\"#333\">zeta zeta zeta zeta zeta</text>\n<line x1=\"344.2\" x2=\"344.2\" y1=\"78\" y2=\"234\" stroke=\"#ddd\"/>\n<text x=\"344.2\" y=\"250\" text-anchor=\"middle\" fill=\"#444\">0.01</text>\n<line x1=\"409.4\" x2=\"409.4\" y1=\"78\" y2=\"234\" stroke=\"#ddd\"/>\n<text x=\"409.4\" y=\"250\" text-anchor=\"middle\" fill=\"#444\">0.1</text>\n<line x1=\"474.6\" x2=\"474.6\" y1=\"78\" y2=\"234\" stroke=\"#ddd\"/>\n<text x=\"474.6\" y=\"250\" text-anchor=\"middle\" fill=\"#444\">1</text>\n<line x1=\"539.9\" x2=\"539.9\" y1=\"78\" y2=\"234\" stroke=\"#ddd\"/>\n<text x=\"539.9\" y=\"250\" text-anchor=\"middle\" fill=\"#444\">10</text>\n<line x1=\"605.1\" x2=\"605.1\" y1=\"78\" y2=\"234\" stroke=\"#ddd\"/>\n<text x=\"605.1\" y=\"250\" text-anchor=\"middle\" fill=\"#444\">100</text>\n<line x1=\"670.3\" x2=\"670.3\" y1=\"78\" y2=\"234\" stroke=\"#ddd\"/>\n<text x=\"670.3\" y=\"250\" text-anchor=\"middle\" fill=\"#444\">1000</text>\n<line x1=\"735.5\" x2=\"735.5\" y1=\"78\" y2=\"234\" stroke=\"#ddd\"/>\n<text x=\"735.5\" y=\"250\" text-anchor=\"middle\" fill=\"#444\">10000</text>\n<line x1=\"800.7\" x2=\"800.7\" y1=\"78\" y2=\"234\" stroke=\"#ddd\"/>\n<text x=\"800.7\" y=\"250\" text-anchor=\"middle\" fill=\"#444\">100000</text>\n<text x=\"560.0\" y=\"268\" text-anchor=\"middle\" fill=\"#444\">µs (log axis)</text>\n<text x=\"292\" y=\"121.0\" text-anchor=\"end\" fill=\"#222\">first group</text>\n<line x1=\"300\" x2=\"486.1\" y1=\"89.0\" y2=\"89.0\" stroke=\"#3d6fb6\" stroke-opacity=\"0.35\"/>\n<circle cx=\"486.1\" cy=\"89.0\" r=\"4.2\" fill=\"#3d6fb6\"/>\n<text x=\"494.1\" y=\"93\" fill=\"#333\" font-size=\"10\">1.5</text>\n<line x1=\"300\" x2=\"696.2\" y1=\"122.0\" y2=\"122.0\" stroke=\"#d1495b\" stroke-opacity=\"0.35\"/>\n<polygon points=\"696.2,117.8 700.2,125.6 692.2,125.6\" fill=\"#d1495b\"/>\n<text x=\"704.2\" y=\"126\" fill=\"#333\" font-size=\"10\">2.5e+03</text>\n<line x1=\"300\" x2=\"310.1\" y1=\"133.0\" y2=\"133.0\" stroke=\"#7b5ea7\" stroke-opacity=\"0.35\"/>\n<polygon points=\"306.1,129.4 314.1,129.4 310.1,137.2\" fill=\"#7b5ea7\"/>\n<text x=\"318.1\" y=\"137\" fill=\"#333\" font-size=\"10\">0.003</text>\n<line x1=\"300\" x2=\"529.8\" y1=\"144.0\" y2=\"144.0\" stroke=\"#8c564b\" stroke-opacity=\"0.35\"/>\n<path d=\"M526.5,140.7 L533.0,147.3 M526.5,147.3 L533.0,140.7\" fill=\"none\" stroke=\"#8c564b\" stroke-width=\"1.8\" stroke-linecap=\"round\"/>\n<text x=\"537.8\" y=\"148\" fill=\"#333\" font-size=\"10\">7</text>\n<text x=\"292\" y=\"196.0\" text-anchor=\"end\" fill=\"#222\">second</text>\n<line x1=\"300\" x2=\"545.0\" y1=\"164.0\" y2=\"164.0\" stroke=\"#3d6fb6\" stroke-opacity=\"0.35\"/>\n<circle cx=\"545.0\" cy=\"164.0\" r=\"4.2\" fill=\"#3d6fb6\"/>\n<text x=\"553.0\" y=\"168\" fill=\"#333\" font-size=\"10\">12</text>\n<line x1=\"300\" x2=\"466.5\" y1=\"175.0\" y2=\"175.0\" stroke=\"#b8640b\" stroke-opacity=\"0.35\"/>\n<rect x=\"462.9\" y=\"171.4\" width=\"7.1\" height=\"7.1\" fill=\"#b8640b\"/>\n<text x=\"474.5\" y=\"179\" fill=\"#333\" font-size=\"10\">0.75</text>\n<line x1=\"300\" x2=\"505.8\" y1=\"186.0\" y2=\"186.0\" stroke=\"#2a9d8f\" stroke-opacity=\"0.35\"/>\n<polygon points=\"505.8,181.8 510.0,186.0 505.8,190.2 501.6,186.0\" fill=\"#2a9d8f\"/>\n<text x=\"513.8\" y=\"190\" fill=\"#333\" font-size=\"10\">3</text>\n<line x1=\"300\" x2=\"605.1\" y1=\"208.0\" y2=\"208.0\" stroke=\"#7b5ea7\" stroke-opacity=\"0.35\"/>\n<polygon points=\"601.1,204.4 609.0,204.4 605.1,212.2\" fill=\"#7b5ea7\"/>\n<text x=\"613.1\" y=\"212\" fill=\"#333\" font-size=\"10\">100</text>\n<line x1=\"300\" x2=\"806.7\" y1=\"219.0\" y2=\"219.0\" stroke=\"#8c564b\" stroke-opacity=\"0.35\"/>\n<path d=\"M803.4,215.7 L810.0,222.3 M803.4,222.3 L810.0,215.7\" fill=\"none\" stroke=\"#8c564b\" stroke-width=\"1.8\" stroke-linecap=\"round\"/>\n<text x=\"814.7\" y=\"223\" fill=\"#333\" font-size=\"10\">1.23e+05</text>\n</svg>"

const wantLineSVG = "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"740\" height=\"380\" viewBox=\"0 0 740 380\" font-family=\"Helvetica,Arial,sans-serif\" font-size=\"12\">\n<rect width=\"100%\" height=\"100%\" fill=\"#fff\"/>\n<text x=\"16\" y=\"24\" font-size=\"15\" font-weight=\"bold\" fill=\"#111\">Lines</text>\n<text x=\"16\" y=\"44\" fill=\"#555\">sub</text>\n<line x1=\"70\" x2=\"570\" y1=\"305.6\" y2=\"305.6\" stroke=\"#e5e5e5\"/><text x=\"64\" y=\"309.6\" text-anchor=\"end\" fill=\"#444\">10</text>\n<line x1=\"70\" x2=\"570\" y1=\"245.4\" y2=\"245.4\" stroke=\"#e5e5e5\"/><text x=\"64\" y=\"249.4\" text-anchor=\"end\" fill=\"#444\">20</text>\n<line x1=\"70.0\" x2=\"70.0\" y1=\"74\" y2=\"320\" stroke=\"#eee\"/><text x=\"70.0\" y=\"336\" text-anchor=\"middle\" fill=\"#444\">1</text>\n<line x1=\"195.0\" x2=\"195.0\" y1=\"74\" y2=\"320\" stroke=\"#eee\"/><text x=\"195.0\" y=\"336\" text-anchor=\"middle\" fill=\"#444\">2</text>\n<line x1=\"570.0\" x2=\"570.0\" y1=\"74\" y2=\"320\" stroke=\"#eee\"/><text x=\"570.0\" y=\"336\" text-anchor=\"middle\" fill=\"#444\">5</text>\n<text x=\"320.0\" y=\"368\" text-anchor=\"middle\" fill=\"#333\">threads</text>\n<text x=\"16\" y=\"66\" fill=\"#333\">µs</text>\n<path d=\"M70.0,308.6 L195.0,292.0 L320.0,245.4 L570.0,185.3\" fill=\"none\" stroke=\"#3d6fb6\" stroke-width=\"2\"/>\n<circle cx=\"70.0\" cy=\"308.6\" r=\"4.0\" fill=\"#3d6fb6\"/>\n<circle cx=\"195.0\" cy=\"292.0\" r=\"4.0\" fill=\"#3d6fb6\"/>\n<circle cx=\"320.0\" cy=\"245.4\" r=\"4.0\" fill=\"#3d6fb6\"/>\n<circle cx=\"570.0\" cy=\"185.3\" r=\"4.0\" fill=\"#3d6fb6\"/>\n<line x1=\"578\" x2=\"602\" y1=\"85\" y2=\"85\" stroke=\"#3d6fb6\" stroke-width=\"2\"/><circle cx=\"590.0\" cy=\"85.0\" r=\"4.0\" fill=\"#3d6fb6\"/><text x=\"608\" y=\"89\" fill=\"#333\">min</text>\n<path d=\"M70.0,299.5 L570.0,137.1\" fill=\"none\" stroke=\"#b8640b\" stroke-width=\"2\" stroke-dasharray=\"2,2\"/>\n<polygon points=\"70.0,295.5 74.0,299.5 70.0,303.5 66.0,299.5\" fill=\"#b8640b\"/>\n<polygon points=\"570.0,133.1 574.0,137.1 570.0,141.1 566.0,137.1\" fill=\"#b8640b\"/>\n<line x1=\"578\" x2=\"602\" y1=\"121\" y2=\"121\" stroke=\"#b8640b\" stroke-width=\"2\" stroke-dasharray=\"2,2\"/><polygon points=\"590.0,117.0 594.0,121.0 590.0,125.0 586.0,121.0\" fill=\"#b8640b\"/><text x=\"608\" y=\"125\" fill=\"#333\">med</text>\n</svg>"

const wantLogLineSVG = "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"740\" height=\"380\" viewBox=\"0 0 740 380\" font-family=\"Helvetica,Arial,sans-serif\" font-size=\"12\">\n<rect width=\"100%\" height=\"100%\" fill=\"#fff\"/>\n<text x=\"16\" y=\"24\" font-size=\"15\" font-weight=\"bold\" fill=\"#111\">Lines</text>\n<text x=\"16\" y=\"44\" fill=\"#555\">sub</text>\n<line x1=\"70\" x2=\"570\" y1=\"284.1\" y2=\"284.1\" stroke=\"#e5e5e5\"/><text x=\"64\" y=\"288.1\" text-anchor=\"end\" fill=\"#444\">10</text>\n<line x1=\"70\" x2=\"570\" y1=\"193.3\" y2=\"193.3\" stroke=\"#e5e5e5\"/><text x=\"64\" y=\"197.3\" text-anchor=\"end\" fill=\"#444\">20</text>\n<line x1=\"70.0\" x2=\"70.0\" y1=\"74\" y2=\"320\" stroke=\"#eee\"/><text x=\"70.0\" y=\"336\" text-anchor=\"middle\" fill=\"#444\">1</text>\n<line x1=\"285.3\" x2=\"285.3\" y1=\"74\" y2=\"320\" stroke=\"#eee\"/><text x=\"285.3\" y=\"336\" text-anchor=\"middle\" fill=\"#444\">2</text>\n<line x1=\"570.0\" x2=\"570.0\" y1=\"74\" y2=\"320\" stroke=\"#eee\"/><text x=\"570.0\" y=\"336\" text-anchor=\"middle\" fill=\"#444\">5</text>\n<text x=\"320.0\" y=\"368\" text-anchor=\"middle\" fill=\"#333\">threads</text>\n<text x=\"16\" y=\"66\" fill=\"#333\">µs</text>\n<path d=\"M70.0,290.8 L285.3,257.5 L411.3,193.3 L570.0,140.2\" fill=\"none\" stroke=\"#3d6fb6\" stroke-width=\"2\"/>\n<circle cx=\"70.0\" cy=\"290.8\" r=\"4.0\" fill=\"#3d6fb6\"/>\n<circle cx=\"285.3\" cy=\"257.5\" r=\"4.0\" fill=\"#3d6fb6\"/>\n<circle cx=\"411.3\" cy=\"193.3\" r=\"4.0\" fill=\"#3d6fb6\"/>\n<circle cx=\"570.0\" cy=\"140.2\" r=\"4.0\" fill=\"#3d6fb6\"/>\n<line x1=\"578\" x2=\"602\" y1=\"85\" y2=\"85\" stroke=\"#3d6fb6\" stroke-width=\"2\"/><circle cx=\"590.0\" cy=\"85.0\" r=\"4.0\" fill=\"#3d6fb6\"/><text x=\"608\" y=\"89\" fill=\"#333\">min</text>\n<path d=\"M70.0,271.6 L570.0,109.2\" fill=\"none\" stroke=\"#b8640b\" stroke-width=\"2\" stroke-dasharray=\"2,2\"/>\n<polygon points=\"70.0,267.6 74.0,271.6 70.0,275.6 66.0,271.6\" fill=\"#b8640b\"/>\n<polygon points=\"570.0,105.2 574.0,109.2 570.0,113.2 566.0,109.2\" fill=\"#b8640b\"/>\n<line x1=\"578\" x2=\"602\" y1=\"121\" y2=\"121\" stroke=\"#b8640b\" stroke-width=\"2\" stroke-dasharray=\"2,2\"/><polygon points=\"590.0,117.0 594.0,121.0 590.0,125.0 586.0,121.0\" fill=\"#b8640b\"/><text x=\"608\" y=\"125\" fill=\"#333\">med</text>\n</svg>"

var summaryFixture = map[string]string{
	"ops/r1.txt":                    "OJAS_OP op=add dir=fwd shape=[4,8] threads=1 min_ms=1.0\nOJAS_OP op=add dir=fwd shape=[4,8] threads=6 min_ms=0.5\nOJAS_OP op=sdpa dir=fwd shape=[1,2,3] threads=1 min_ms=12.5\nOJAS_OP op=clip dir=step shape=[9] threads=1 min_ms=0.25\nOJAS_OP op=block dir=fwd shape=[b] threads=1 min_ms=20.0\nOJAS_OP op=block dir=step shape=[b] threads=1 min_ms=45.0\nOJAS_OP op=rms_norm dir=fwd shape=[r] threads=1 min_ms=0.1\nOJAS_OP op=rms_norm dir=bwd shape=[r] threads=1 min_ms=0.2\nOJAS_OP op=add dir=bwd shape=[4,8] threads=1 min_ms=0.3\nnoise line\n",
	"ops/r2.txt":                    "OJAS_OP op=add dir=fwd shape=[4,8] threads=1 min_ms=1.3\nOJAS_OP op=add dir=fwd shape=[4,8] threads=6 min_ms=0.55\nOJAS_OP op=sdpa dir=fwd shape=[1,2,3] threads=1 min_ms=11.0\nOJAS_OP op=clip dir=step shape=[9] threads=1 min_ms=0.2\n",
	"ops/t1.txt":                    "TORCH_OP op=add dir=fwd variant=default min_ms=2.0\nTORCH_OP op=sdpa dir=fwd variant=math min_ms=10.0\nTORCH_OP op=sdpa dir=fwd variant=default min_ms=9.0\nTORCH_OP op=clip dir=step variant=default min_ms=0.0\nTORCH_OP op=block dir=fwd variant=math min_ms=25.0\nTORCH_OP op=block dir=step variant=math min_ms=50.0\n",
	"ops/t2.txt":                    "TORCH_OP op=add dir=fwd variant=default min_ms=3.0\nTORCH_OP op=sdpa dir=fwd variant=math min_ms=13.0\n",
	"ops/parity.txt":                "PARITY op=add dir=fwd variant=default out=y ok=True norm_err=1.5e-07 tol=1e-5\nPARITY op=add dir=fwd variant=default out=z ok=True norm_err=3e-08 tol=1e-5\nPARITY op=sdpa dir=fwd variant=math out=o ok=False norm_err=2e-3 tol=1e-4\nPARITY op=clip dir=step variant=default out=norm ok=False norm_err=0.004 tol=1e-4\nPARITY op=clip dir=step variant=default out=g ok=False norm_err=0.00401 tol=1e-4\nPARITY op=clip dir=step variant=default out=h ok=False norm_err=0.5 tol=1e-4\nPARITY op=block dir=fwd variant=math out=y ok=False tol=1e-3\nPARITY_F64 op=sdpa dir=fwd out=o ojas_ok=False ojas_err=1e-2 torch_err=1e-6\nPARITY_F64 op=clip dir=step out=norm ojas_ok=True ojas_err=1e-8 torch_err=0.004\n",
	"hot/ops-1-base.txt":            "OJAS_OP op=mul dir=fwd min_ms=2.0\nOJAS_OP op=adamw_50304x768 dir=step min_ms=8.0\n",
	"hot/ops-3-base.txt":            "OJAS_OP op=mul dir=fwd min_ms=2.5\n",
	"hot/ops-1-after.txt":           "OJAS_OP op=mul dir=fwd min_ms=1.0\nOJAS_OP op=adamw_50304x768 dir=step min_ms=4.0\nOJAS_OP op=conv dir=bwd variant=im2col min_ms=3.0\n",
	"hot/ops-2-after.txt":           "OJAS_OP op=mul dir=fwd min_ms=1.2\n",
	"hot/ops-3-after.txt":           "OJAS_OP op=mul dir=fwd min_ms=0.9\n",
	"hot/ops-1-torch.txt":           "TORCH_OP op=mul dir=fwd variant=default min_ms=1.5\nTORCH_OP op=adamw_50304x768 dir=step variant=fused min_ms=5.0\n",
	"hot/tape-1-after.txt":          "junk OJAS_TAPE\nOJAS_TAPE row=fanin min_ms=4.0\n",
	"hot/tape-1-base.txt":           "OJAS_TAPE row=fanin min_ms=5.0\n",
	"hot/notes.txt":                 "ignored\n",
	"sweep/round1/m.jsonl":          "{\"runtime\": \"ojas-metal\", \"row\": \"_device\", \"status\": \"info\"}\n{\"runtime\": \"ojas-metal\", \"row\": \"sweep_silu_n1\", \"status\": \"ok\", \"min_ms\": 1.0, \"median_ms\": 1.1}\n{\"runtime\": \"ojas-metal\", \"row\": \"sweep_silu_n1000\", \"status\": \"ok\", \"min_ms\": 1.5, \"median_ms\": 1.6}\n{\"runtime\": \"ojas-metal\", \"row\": \"sweep_silu_n1000000\", \"status\": \"ok\", \"min_ms\": 4.0, \"median_ms\": 4.4}\n{\"runtime\": \"ojas-metal\", \"row\": \"sweep_decode_b1\", \"status\": \"ok\", \"min_ms\": 2.0, \"median_ms\": 2.2}\n{\"runtime\": \"ojas-metal\", \"row\": \"sweep_decode_b4\", \"status\": \"ok\", \"min_ms\": 3.0, \"median_ms\": 3.3}\n{\"runtime\": \"ojas-metal\", \"row\": \"sweep_decode_x4\", \"status\": \"ok\", \"min_ms\": 7.0, \"median_ms\": 7.7}\n{\"runtime\": \"ojas-wgpu\", \"row\": \"sweep_silu_n1000\", \"status\": \"ok\", \"min_ms\": 2.0, \"median_ms\": 2.1}\n{\"runtime\": \"torch-mps\", \"row\": \"sweep_silu_n1\", \"status\": \"ok\", \"min_ms\": 0.5, \"median_ms\": 0.6}\n{\"runtime\": \"torch-mps\", \"row\": \"sweep_silu_n1000\", \"status\": \"failed\", \"detail\": \"x\"}\n{\"runtime\": \"torch-mps\", \"row\": \"sweep_decode_b4\", \"status\": \"ok\", \"min_ms\": 1.0, \"median_ms\": 1.2}\n\n",
	"sweep/round2/m.jsonl":          "{\"runtime\": \"ojas-metal\", \"row\": \"sweep_silu_n1\", \"status\": \"ok\", \"min_ms\": 1.2, \"median_ms\": 1.3}\n{\"runtime\": \"ojas-metal\", \"row\": \"sweep_silu_n1000\", \"status\": \"ok\", \"min_ms\": 1.4, \"median_ms\": 1.9}\n{\"runtime\": \"ojas-metal\", \"row\": \"sweep_silu_n1000000\", \"status\": \"ok\", \"min_ms\": 3.0, \"median_ms\": 5.0}\n{\"runtime\": \"ojas-metal\", \"row\": \"sweep_decode_b4\", \"status\": \"ok\", \"min_ms\": 3.1, \"median_ms\": 3.0}\n{\"runtime\": \"torch-mps\", \"row\": \"sweep_silu_n1000\", \"status\": \"ok\", \"min_ms\": 0.7, \"median_ms\": 0.8}\n",
	"dec/round1/metal-before.jsonl": "{\"runtime\": \"ojas-metal\", \"row\": \"_load\", \"status\": \"info\"}\n{\"runtime\": \"ojas-metal\", \"row\": \"gen_prefill_p32\", \"status\": \"ok\", \"min_ms\": 9.0, \"median_ms\": 9.5}\n{\"runtime\": \"ojas-metal\", \"row\": \"gen_greedy_p32_n32\", \"status\": \"ok\", \"min_ms\": 320.0, \"median_ms\": 330.25}\n",
	"dec/round1/metal-after.jsonl":  "{\"runtime\": \"ojas-metal\", \"row\": \"gen_prefill_p32\", \"status\": \"ok\", \"min_ms\": 8.5, \"median_ms\": 9.0}\n{\"runtime\": \"ojas-metal\", \"row\": \"gen_greedy_p32_n32\", \"status\": \"ok\", \"min_ms\": 300, \"median_ms\": 310}\n",
	"dec/round2/metal-before.jsonl": "{\"runtime\": \"ojas-metal\", \"row\": \"gen_prefill_p32\", \"status\": \"ok\", \"min_ms\": 9.2, \"median_ms\": 9.9}\n{\"runtime\": \"ojas-metal\", \"row\": \"gen_greedy_p32_n32\", \"status\": \"ok\", \"min_ms\": 321.0, \"median_ms\": 331.0}\n",
	"dec/round2/metal-after.jsonl":  "{\"runtime\": \"ojas-metal\", \"row\": \"gen_greedy_p32_n32\", \"status\": \"ok\", \"min_ms\": 299.0, \"median_ms\": 305.5}\n",
}

const wantBenchOps = "rounds: ojas 2, torch 2; times in ms, min over rounds\n| op | dir | shape | ojas 1t | ojas 6t | torch | ratio 1t | ratio 6t | torch alt | spread>15% | parity |\n|---|---|---|---|---|---|---|---|---|---|---|\n| add | fwd | [4,8] | 1.000 | 0.500 | 2.000 | 2.00 | 4.00 | — | ojas1t 30%, torch 50% | pass 1.5e-07 (tol 1e-5) |\n| sdpa | fwd | [1,2,3] | 11.0 | — | 10.0 (math) | 0.91 | — | 9.000 (default) | torch 30% | FAIL (tol 1e-4); FAIL o: ojas off f64 by 1.0e-02 (torch 1.0e-06) |\n| clip | step | [9] | 0.200 | — | 0.000 | — | — | — | ojas1t 25% | FAIL (tol 1e-4); norm: torch off f64 by 4.0e-03, ojas 1.0e-08; g: 4.0e-03, inherits torch's f64 miss above; FAIL h 5.0e-01 |\n| block | fwd | [b] | 20.0 | — | 25.0 (math) | 1.25 | — | — | no | FAIL (tol 1e-3); FAIL y nan |\n| block | step | [b] | 45.0 | — | 50.0 (math) | 1.11 | — | — | no | MISSING |\n| rms_norm | fwd | [r] | 0.100 | — | — | — | — | — | no | MISSING |\n| rms_norm | bwd | [r] | 0.200 | — | — | — | — | — | no | MISSING |\n| add | bwd | [4,8] | 0.300 | — | — | — | — | — | no | MISSING |\nblock, ojas 1t: sum of op rows fwd 13.20 + bwd 6.40 = 19.60 ms; measured fwd 20.0, step 45.0, step - fwd 25.0\nblock, ojas 6t: sum of op rows fwd 1.00 + bwd 3.00 = 4.00 ms; measured fwd —, step —, step - fwd —\nblock, torch: sum of op rows fwd 14.00 + bwd 12.00 = 26.00 ms; measured fwd 25.0, step 50.0, step - fwd 25.0\n"

const wantCPUAB = "rounds=3; cells are ms, min over rounds of each round's min-of-N\n\n| row | dir | base | after | after/base (min) | after/base (median of rounds) | torch | after/torch |\n| :-- | :-- | --: | --: | --: | --: | --: | --: |\n| adamw_50304x768 | step | 8.0000 | 4.0000 | 0.50 | 0.50 | 5.0000 | 0.80 |\n| conv | bwd/im2col |  | 3.0000 |  |  |  |  |\n| mul | fwd | 2.0000 | 0.9000 | 0.45 | 0.49 | 1.5000 | 0.60 |\n| tape | fanin | 5.0000 | 4.0000 | 0.80 | 0.80 |  |  |\n"

const wantSweepFit = "## silu_forward over N values\n\nCells: min-of-round-minimums median (m) / median-of-medians (d) ms, spread of per-round medians.\n\n| N | ojas-metal | ojas-wgpu | torch-mps | metal/torch d ratio |\n| --: | :-- | :-- | :-- | --: |\n| 1 | 1.100 / 1.200 (18%) | missing | 0.500 / 0.600 (0%) | 0.50x |\n| 1000 | 1.450 / 1.750 (19%) | 2.000 / 2.100 (0%) | failed | -x |\n| 1000000 | 3.500 / 4.700 (14%) | missing | missing | -x |\n\n## Crossover where the per-value work equals the fixed cost\n\n| runtime | stat | floor a = t(1) ms | slope b ns/value | model N* = a/b | direct N (t = 2a) |\n| :-- | :-- | --: | --: | --: | --: |\n| ojas-metal | m | 1.100 | 2.0521 | 0.54M | 0.37M |\n| ojas-metal | d | 1.200 | 2.9530 | 0.41M | 0.22M |\n| ojas-wgpu | m | incomplete (1 sizes) | | | |\n| ojas-wgpu | d | incomplete (1 sizes) | | | |\n| torch-mps | m | incomplete (1 sizes) | | | |\n| torch-mps | d | incomplete (1 sizes) | | | |\n\n## Decode: B requests batched (b) vs B batch-1 calls, one sync (x)\n\nCells: median-of-medians ms (spread). Per-request = cell / B. Extra per call = (x - b) / (B - 1).\n\n| B | runtime | batched b | per request | split x | per request | extra per call |\n| --: | :-- | --: | --: | --: | --: | --: |\n| 1 | ojas-metal | 2.200 (0%) | 2.200 | - | - | - |\n| 1 | ojas-wgpu | missing | - | - | - | - |\n| 1 | torch-mps | missing | - | - | - | - |\n| 4 | ojas-metal | 3.150 (10%) | 0.787 | 7.700 (0%) | 1.925 | 1.517 |\n| 4 | ojas-wgpu | missing | - | missing | - | - |\n| 4 | torch-mps | 1.200 (0%) | 0.300 | missing | - | - |\n"

const wantDecodeAB = "| lane | row | before min_ms | after min_ms | after / before per round, median [min-max] | rounds |\n| :-- | :-- | --: | --: | :-- | --: |\n| metal | gen_greedy_p32_n32 | 320.50 | 299.50 | 0.934 [0.931-0.938] | 2 |\n| metal | gen_prefill_p32 | 9.00 | 8.50 | 0.944 [0.944-0.944] | 1 |\n\n| lane | decode row | before ms / token | after ms / token | after - before ms / token, per round median [min-max] |\n| :-- | :-- | --: | --: | :-- |\n| metal | gen_greedy_p32_n32 | 10.045 | 9.403 | -0.629 [-0.629--0.629] |\n"

// Python 3.14: sum([0.1] * 10) and sum([1e16, 1.0, -1e16]).
const wantSumTenths = 1.0
const wantSumCancel = 1.0

func writeCheckDocsRepo(t *testing.T, extra map[string]string) string {
	t.Helper()
	files := map[string]string{
		"README.md":                  "# ojas\nClean doc.\n",
		"docs/status.md":             "# status\nClean doc.\n",
		"docs/modular-extensions.md": "# modular extensions\nClean doc.\n",
		"site/index.html":            "<html><body>Clean page</body></html>\n",
	}
	for k, v := range extra {
		files[k] = v
	}
	return writeRun(t, files)
}

func TestCheckDocsPassesOnCleanRepo(t *testing.T) {
	dir := writeCheckDocsRepo(t, map[string]string{
		"README.md": "Clean run: `bench/results/2026-11-01-clean/summary.md`.\n",
		"bench/results/2026-11-01-clean/summary.md": "git: abcdef (dirty files: 0)\n| row | ratio | flag |\n| add | 1.20x |  |\n",
	})
	var out, errb bytes.Buffer
	if code := runCheckDocs(dir, &out, &errb); code != 0 {
		t.Fatalf("exit %d, stdout %q, stderr %q; want 0", code, out.String(), errb.String())
	}
}

func TestCheckDocsRejectsDirtyTree(t *testing.T) {
	dir := writeCheckDocsRepo(t, map[string]string{
		"README.md":                              "Quoted: `bench/results/2026-10-02-r5/summary.md`.\n",
		"bench/results/2026-10-02-r5/summary.md": "git: dab2a12 (dirty files: 227)\n| add | 1.07x |  |\n",
	})
	var out, errb bytes.Buffer
	if code := runCheckDocs(dir, &out, &errb); code == 0 {
		t.Fatalf("exit 0 on dirty-tree citation; want non-zero")
	}
	if !strings.Contains(errb.String(), "dirty git tree (dirty files: 227)") {
		t.Errorf("stderr %q does not mention dirty git tree", errb.String())
	}
}

func TestCheckDocsRejectsNoisyRows(t *testing.T) {
	summary := "git: abcdef (dirty files: 0)\n| row | ratio | flag |\n| ok_row | 1.10x |  |\n| bad_row | 1.71x | noisy - not quoted |\n"

	// Whole-summary reference fails when summary contains noisy rows.
	dir := writeCheckDocsRepo(t, map[string]string{
		"site/index.html":                        "<p>See bench/results/2026-10-02-r5/summary.md</p>\n",
		"bench/results/2026-10-02-r5/summary.md": summary,
	})
	var out, errb bytes.Buffer
	if code := runCheckDocs(dir, &out, &errb); code == 0 {
		t.Fatalf("exit 0 on noisy summary citation; want non-zero")
	}
	if !strings.Contains(errb.String(), "noisy - not quoted") {
		t.Errorf("stderr %q does not mention noisy - not quoted", errb.String())
	}

	// Specific noisy line reference fails.
	dir2 := writeCheckDocsRepo(t, map[string]string{
		"README.md":                              "Row: `bench/results/2026-10-02-r5/summary.md:4`.\n",
		"bench/results/2026-10-02-r5/summary.md": summary,
	})
	out.Reset()
	errb.Reset()
	if code := runCheckDocs(dir2, &out, &errb); code == 0 {
		t.Fatalf("exit 0 on noisy row line citation; want non-zero")
	}
	if !strings.Contains(errb.String(), "summary.md:4") || !strings.Contains(errb.String(), "noisy - not quoted") {
		t.Errorf("stderr %q does not identify noisy line 4", errb.String())
	}

	// Specific clean line reference passes when git tree is clean.
	dir3 := writeCheckDocsRepo(t, map[string]string{
		"README.md":                              "Row: `bench/results/2026-10-02-r5/summary.md:3`.\n",
		"bench/results/2026-10-02-r5/summary.md": summary,
	})
	out.Reset()
	errb.Reset()
	if code := runCheckDocs(dir3, &out, &errb); code != 0 {
		t.Fatalf("exit %d on clean row line citation, stderr %q; want 0", code, errb.String())
	}
}

func TestCheckDocsRejectsTmpScripts(t *testing.T) {
	// /tmp/ script directly in a public doc.
	dir := writeCheckDocsRepo(t, map[string]string{
		"docs/status.md": "Run `python3 /tmp/ojas_cpu_bench.py`.\n",
	})
	var out, errb bytes.Buffer
	if code := runCheckDocs(dir, &out, &errb); code == 0 {
		t.Fatalf("exit 0 on /tmp/ script in doc; want non-zero")
	}
	if !strings.Contains(errb.String(), "/tmp/ojas_cpu_bench.py") {
		t.Errorf("stderr %q does not mention /tmp/ojas_cpu_bench.py", errb.String())
	}

	// /tmp/ script inside a referenced bench/results summary.
	dir2 := writeCheckDocsRepo(t, map[string]string{
		"README.md": "See `bench/results/2026-11-02-tmp/summary.md`.\n",
		"bench/results/2026-11-02-tmp/summary.md": "Command: python3 /tmp/run_bench.py\n",
	})
	out.Reset()
	errb.Reset()
	if code := runCheckDocs(dir2, &out, &errb); code == 0 {
		t.Fatalf("exit 0 on /tmp/ script in referenced summary; want non-zero")
	}
	if !strings.Contains(errb.String(), "/tmp/run_bench.py") {
		t.Errorf("stderr %q does not mention /tmp/run_bench.py", errb.String())
	}
}

func TestCheckDocsRejectsMissingArtifact(t *testing.T) {
	dir := writeCheckDocsRepo(t, map[string]string{
		"README.md": "See `bench/results/does-not-exist/summary.md`.\n",
	})
	var out, errb bytes.Buffer
	if code := runCheckDocs(dir, &out, &errb); code == 0 {
		t.Fatalf("exit 0 on missing bench/results directory; want non-zero")
	}
}

func TestCheckDocsResolvesDocRelativeBenchResults(t *testing.T) {
	dir := writeCheckDocsRepo(t, map[string]string{
		"docs/status.md":                                        "Raw file: `bench/results/qwen35_prefill_score_h2h_m5pro.txt`.\n",
		"docs/bench/results/PROVENANCE.md":                      "# Imported\n- `gemm_speed_ladder_m5pro.json`\n",
		"docs/bench/results/qwen35_prefill_score_h2h_m5pro.txt": "# Clean paired run\n# Earlier attempts were refused and are not results.\n",
	})
	var out, errb bytes.Buffer
	if code := runCheckDocs(dir, &out, &errb); code != 0 {
		t.Fatalf("exit %d, stdout %q, stderr %q; want 0", code, out.String(), errb.String())
	}
	if !strings.Contains(out.String(), "4 docs checked") {
		t.Errorf("stdout %q does not confirm 4 docs checked", out.String())
	}
}

func TestCheckDocsRejectsProvenanceImports(t *testing.T) {
	dir := writeCheckDocsRepo(t, map[string]string{
		"docs/status.md":                                  "See `bench/results/gemm_speed_ladder_m5pro.json`.\n",
		"docs/bench/results/PROVENANCE.md":                "# Imported\n- `gemm_speed_ladder_m5pro.json`\n",
		"docs/bench/results/gemm_speed_ladder_m5pro.json": "{}\n",
	})
	var out, errb bytes.Buffer
	if code := runCheckDocs(dir, &out, &errb); code == 0 {
		t.Fatalf("exit 0 on PROVENANCE.md imported artifact; want non-zero")
	}
	if !strings.Contains(errb.String(), "PROVENANCE.md") {
		t.Errorf("stderr %q does not mention PROVENANCE.md", errb.String())
	}
}

func TestCheckDocsRejectsExceeds10Percent(t *testing.T) {
	dir := writeCheckDocsRepo(t, map[string]string{
		"docs/status.md": "See `bench/results/gemm_panel_walk_m5pro.txt`.\n",
		"docs/bench/results/gemm_panel_walk_m5pro.txt": "walk_nn_lmhead_50304 (self-spread 27.0%)\n  EXCEEDS 10%: ratios below are not comparable\n",
	})
	var out, errb bytes.Buffer
	if code := runCheckDocs(dir, &out, &errb); code == 0 {
		t.Fatalf("exit 0 on EXCEEDS 10%% artifact; want non-zero")
	}
	if !strings.Contains(errb.String(), "EXCEEDS 10%") {
		t.Errorf("stderr %q does not mention EXCEEDS 10%%", errb.String())
	}
}

func TestCheckDocsRejectsRefusedPairedVerdicts(t *testing.T) {
	cases := map[string]string{
		"text no verdict":         "bf16 GEMM vs PyTorch 2.15 MPS: NO VERDICT AT THE 1.25x BOUND\n",
		"refused by bench_paired": "Every paired series set was refused by bench_paired.\n",
		"json refused verdict":    `{"verdict": "refused", "rounds": 6}` + "\n",
		"json refused status":     `{"status": "refused", "rounds": 6}` + "\n",
		"verdict beside an error": `{"verdict": "refused", "status": "refused", "error": "CapacityExceeded { cap: 1 }"}` + "\n",
	}
	for name, body := range cases {
		dir := writeCheckDocsRepo(t, map[string]string{
			"docs/status.md":                      "See `bench/results/verdict_case.txt`.\n",
			"docs/bench/results/verdict_case.txt": body,
		})
		var out, errb bytes.Buffer
		if code := runCheckDocs(dir, &out, &errb); code == 0 {
			t.Errorf("%s: exit 0 on refused paired verdict; want non-zero", name)
		} else if !strings.Contains(errb.String(), "refused paired verdict") {
			t.Errorf("%s: stderr %q does not mention refused paired verdict", name, errb.String())
		}
	}
}
func TestCheckDocsSubdirLocalFlatResult(t *testing.T) {
	// Clean doc-relative flat file passes.
	dir := writeCheckDocsRepo(t, map[string]string{
		"docs/status.md": "Raw file: `bench/results/qwen35_prefill_score_h2h_m5pro.txt`.\n",
		"docs/bench/results/qwen35_prefill_score_h2h_m5pro.txt": "git: abcdef (dirty files: 0)\nscore ok\n",
	})
	var out, errb bytes.Buffer
	if code := runCheckDocs(dir, &out, &errb); code != 0 {
		t.Fatalf("exit %d on clean doc-relative local flat result, stderr %q; want 0", code, errb.String())
	}

	// Missing doc-relative flat file fails.
	dirMissing := writeCheckDocsRepo(t, map[string]string{
		"docs/status.md": "Raw file: `bench/results/missing_m5pro.txt`.\n",
	})
	out.Reset()
	errb.Reset()
	if code := runCheckDocs(dirMissing, &out, &errb); code == 0 {
		t.Fatalf("exit 0 on missing doc-relative local flat result; want non-zero")
	}

	// Dirty tree in doc-relative flat file fails.
	dirDirty := writeCheckDocsRepo(t, map[string]string{
		"docs/status.md":                     "Raw file: `bench/results/dirty_m5pro.txt`.\n",
		"docs/bench/results/dirty_m5pro.txt": "git: abcdef (dirty files: 3)\n",
	})
	out.Reset()
	errb.Reset()
	if code := runCheckDocs(dirDirty, &out, &errb); code == 0 {
		t.Fatalf("exit 0 on dirty doc-relative local flat result; want non-zero")
	}
	if !strings.Contains(errb.String(), "dirty git tree (dirty files: 3)") {
		t.Errorf("stderr %q does not mention dirty git tree", errb.String())
	}
}

func TestCheckDocsRejectsSiblingRepoPaths(t *testing.T) {
	cases := map[string]struct {
		doc  string
		want string
	}{
		"SpikeTrack path in modular-extensions": {
			doc:  "See `SpikeTrack/bench/results/coreml-trunk/README.md`.\n",
			want: "SpikeTrack/bench/results/coreml-trunk/README.md",
		},
		"gemma-metal decisions in modular-extensions": {
			doc:  "The Gemma half is `gemma-metal/DECISIONS.md` D20.\n",
			want: "gemma-metal/DECISIONS.md",
		},
		"gemma-metal bench results in modular-extensions": {
			doc:  "Measured in `gemma-metal/bench/results/gemv_fraction_of_peak_20261104/`.\n",
			want: "gemma-metal/bench/results/gemv_fraction_of_peak_20261104/",
		},
	}
	for name, tc := range cases {
		dir := writeCheckDocsRepo(t, map[string]string{
			"docs/modular-extensions.md": tc.doc,
		})
		var out, errb bytes.Buffer
		if code := runCheckDocs(dir, &out, &errb); code == 0 {
			t.Errorf("%s: exit 0 on sibling-repo path; want non-zero", name)
			continue
		}
		if !strings.Contains(errb.String(), "external sibling-repo path") || !strings.Contains(errb.String(), tc.want) {
			t.Errorf("%s: stderr %q does not flag %q", name, errb.String(), tc.want)
		}
	}
}

func TestCheckDocsRejectsNonQuietArtifact(t *testing.T) {
	dir := writeCheckDocsRepo(t, map[string]string{
		"docs/modular-extensions.md":                     "See `bench/results/2026-10-30-gemm-class/summary.md`.\n",
		"bench/results/2026-10-30-gemm-class/summary.md": "The machine had load averages of 7-10, so it was not quiet.\n",
	})
	var out, errb bytes.Buffer
	if code := runCheckDocs(dir, &out, &errb); code == 0 {
		t.Fatalf("exit 0 on non-quiet bench/results summary; want non-zero")
	}
	if !strings.Contains(errb.String(), "not quiet") {
		t.Errorf("stderr %q does not mention non-quiet run", errb.String())
	}
}

func TestCheckDocsAllowsRetractedModularExtensions(t *testing.T) {
	dir := writeCheckDocsRepo(t, map[string]string{
		"docs/modular-extensions.md": "# Modular Extensions\n\n" +
			"External SpikeTrack and gemma-metal figures are retracted and unverified in this repo.\n" +
			"See `bench/results/2026-11-04-conv2d-tensorops/README.md` for opt-in Conv2dTensorOps caveats.\n",
		"bench/results/2026-11-04-conv2d-tensorops/README.md": "# Conv2dTensorOps\nOpt-in route, defaults to Off.\n",
	})
	var out, errb bytes.Buffer
	if code := runCheckDocs(dir, &out, &errb); code != 0 {
		t.Fatalf("exit %d on clean retracted modular-extensions.md, stderr %q; want 0", code, errb.String())
	}
}

func TestCheckDocsDiscoversSubdirDocsAndRejectsUnverifiedVSpeedup(t *testing.T) {
	dir := writeCheckDocsRepo(t, map[string]string{
		"docs/apple-silicon/new_note.md": "### Placement win [V]\nCore ML ViT trunk is 0.80x faster.\n",
	})
	var out, errb bytes.Buffer
	if code := runCheckDocs(dir, &out, &errb); code == 0 {
		t.Fatalf("exit 0 on unverified [V] speedup in subdir doc; want non-zero")
	}
	if !strings.Contains(errb.String(), "docs/apple-silicon/new_note.md:1") || !strings.Contains(errb.String(), "unverified [V]") {
		t.Errorf("stderr %q does not report unverified [V] in subdir doc", errb.String())
	}
}

func TestCheckDocsRejectsSiblingRepoPathsInSubdirDocs(t *testing.T) {
	for name, content := range map[string]string{
		"SpikeTrack":  "See `SpikeTrack/bench/results/coreml-trunk/README.md`.\n",
		"gemma-metal": "See `gemma-metal/bench/results/gemv_fraction_of_peak_20261104/`.\n",
	} {
		dir := writeCheckDocsRepo(t, map[string]string{
			"docs/nested/design.md": content,
		})
		var out, errb bytes.Buffer
		if code := runCheckDocs(dir, &out, &errb); code == 0 {
			t.Fatalf("%s: exit 0 on sibling-repo path in subdir doc; want non-zero", name)
		}
		if !strings.Contains(errb.String(), "sibling-repo path") {
			t.Errorf("%s: stderr %q does not report sibling-repo path", name, errb.String())
		}
	}
}

func TestCheckDocsRejectsStaleSparslClaims(t *testing.T) {
	dir := writeCheckDocsRepo(t, map[string]string{
		"docs/notes/sparse.md": "Uses sparsl st-gate and gradient pruning masks.\n",
	})
	var out, errb bytes.Buffer
	if code := runCheckDocs(dir, &out, &errb); code == 0 {
		t.Fatalf("exit 0 on stale sparsl claim; want non-zero")
	}
	if !strings.Contains(errb.String(), "stale unimplemented sparsl claim") {
		t.Errorf("stderr %q does not report stale sparsl claim", errb.String())
	}
}

func TestCheckDocsClaimsManifestValidation(t *testing.T) {
	manifest := `{
  "schema_version": 1,
  "repo": "ojas",
  "claims": [
    {
      "id": "clean-clip",
      "status": "verified",
      "summary": "Clean clip benchmark",
      "evidence": "bench/results/2026-11-01-clean/summary.md",
      "docs": ["docs/nested/perf.md"]
    },
    {
      "id": "old-conv",
      "status": "retracted",
      "summary": "Noisy conv timing",
      "evidence": null,
      "retracted_reason": "Measured on loaded host",
      "docs": ["docs/nested/perf.md"]
    }
  ]
}`

	// Verified claim with [V] and retracted claim noted as retracted -> passes.
	dirOK := writeCheckDocsRepo(t, map[string]string{
		"bench/claims.json":                         manifest,
		"bench/results/2026-11-01-clean/summary.md": "git: abcdef (dirty files: 0)\n| op | ratio |\n| clip | 1.15x |\n",
		"docs/nested/perf.md":                       "Clip [V] (`claim:clean-clip`, `bench/results/2026-11-01-clean/summary.md`).\nOld conv (`claim:old-conv`) is retracted.\n",
	})
	var out, errb bytes.Buffer
	if code := runCheckDocs(dirOK, &out, &errb); code != 0 {
		t.Fatalf("valid manifest failed: exit %d, stderr %q", code, errb.String())
	}

	// Retracted claim cited with active speedup -> fails.
	dirRetracted := writeCheckDocsRepo(t, map[string]string{
		"bench/claims.json":                         manifest,
		"bench/results/2026-11-01-clean/summary.md": "git: abcdef (dirty files: 0)\n",
		"docs/nested/perf.md":                       "Conv is 2.0x faster (`claim:old-conv`).\n",
	})
	out.Reset()
	errb.Reset()
	if code := runCheckDocs(dirRetracted, &out, &errb); code == 0 {
		t.Fatalf("exit 0 on retracted claim with active speedup; want non-zero")
	}
	if !strings.Contains(errb.String(), "retracted claim") {
		t.Errorf("stderr %q does not mention retracted claim", errb.String())
	}

	// Unknown claim ID -> fails.
	dirUnknown := writeCheckDocsRepo(t, map[string]string{
		"bench/claims.json":                         manifest,
		"bench/results/2026-11-01-clean/summary.md": "git: abcdef (dirty files: 0)\n",
		"docs/nested/perf.md":                       "See `claim:does-not-exist`.\n",
	})
	out.Reset()
	errb.Reset()
	if code := runCheckDocs(dirUnknown, &out, &errb); code == 0 {
		t.Fatalf("exit 0 on unknown claim id; want non-zero")
	}
	if !strings.Contains(errb.String(), "unknown claim reference") {
		t.Errorf("stderr %q does not mention unknown claim reference", errb.String())
	}
}

func TestCheckDocsRealRepoPasses(t *testing.T) {
	root, err := filepath.Abs("../..")
	if err != nil {
		t.Fatalf("abs root: %v", err)
	}
	if _, err := os.Stat(filepath.Join(root, "bench", "claims.json")); err != nil {
		t.Fatalf("real repo missing bench/claims.json: %v", err)
	}
	var out, errb bytes.Buffer
	if code := runCheckDocs(root, &out, &errb); code != 0 {
		t.Fatalf("real repo check-docs failed (exit %d): %s", code, errb.String())
	}
	if !strings.Contains(out.String(), "check-docs: ok") {
		t.Errorf("unexpected stdout: %q", out.String())
	}
}

// A row that records a budget refusal is a measurement, not a refused pairing.
func TestCheckDocsAllowsBudgetRefusalRows(t *testing.T) {
	dir := writeCheckDocsRepo(t, map[string]string{
		"docs/status.md": "See `bench/results/2026-11-01-mem/rows.jsonl`.\n",
		"bench/results/2026-11-01-mem/rows.jsonl": `{"arm":"a","status":"refused","phase":"forward","error":"\"CapacityExceeded { requested: 2, cap: 1, live: 0 }\""}` + "\n" +
			`{"arm":"b","status":"refused","phase":"preflight","error":"Contract(\"preflight refused: needs 2 bytes\")"}` + "\n",
	})
	var out, errb bytes.Buffer
	if code := runCheckDocs(dir, &out, &errb); code != 0 {
		t.Fatalf("exit %d on budget-refusal rows, stderr %q; want 0", code, errb.String())
	}
}

// Only a line that retracts the claim may cite its non-quiet artifact, and a
// verified claim may not list an artifact that fails the same checks.
func TestCheckDocsNonQuietArtifactNeedsRetraction(t *testing.T) {
	manifest := func(status, reason string) string {
		return `{"schema_version": 1, "repo": "ojas", "claims": [{"id": "conv", "status": "` + status + `", "summary": "s",
			"evidence": "bench/results/2026-11-01-ok/summary.md", "artifacts": ["bench/results/2026-11-01-loud/summary.md"],
			"retracted_reason": "` + reason + `", "docs": ["docs/status.md"]}]}`
	}
	files := map[string]string{
		"bench/results/2026-11-01-ok/summary.md":   "clean\n",
		"bench/results/2026-11-01-loud/summary.md": "The machine was not quiet.\n",
	}
	run := func(claims, doc string) (int, string) {
		files["bench/claims.json"], files["docs/status.md"] = claims, doc
		var out, errb bytes.Buffer
		code := runCheckDocs(writeCheckDocsRepo(t, files), &out, &errb)
		return code, errb.String()
	}
	if code, msg := run(manifest("retracted", "loaded host"), "Conv is retracted (`bench/results/2026-11-01-loud/summary.md`).\n"); code != 0 {
		t.Errorf("retraction note: exit %d, stderr %q; want 0", code, msg)
	}
	if code, msg := run(manifest("retracted", "loaded host"), "Conv: `bench/results/2026-11-01-loud/summary.md`.\n"); code == 0 || !strings.Contains(msg, "not quiet") {
		t.Errorf("plain citation: exit %d, stderr %q; want a non-quiet violation", code, msg)
	}
	if code, msg := run(manifest("verified", ""), "Clean.\n"); code == 0 || !strings.Contains(msg, "not quiet") {
		t.Errorf("verified claim listing a non-quiet artifact: exit %d, stderr %q; want a violation", code, msg)
	}
}

func TestCheckDocsRequiresReadmeAndLandingPage(t *testing.T) {
	for _, name := range []string{"README.md", "site/index.html"} {
		dir := writeCheckDocsRepo(t, nil)
		if err := os.Remove(filepath.Join(dir, filepath.FromSlash(name))); err != nil {
			t.Fatal(err)
		}
		var out, errb bytes.Buffer
		if code := runCheckDocs(dir, &out, &errb); code == 0 {
			t.Errorf("exit 0 without %s; want non-zero", name)
		}
	}
}

// Citation forms that must not slip past the registry checks: a multiplication
// sign before a space, a [V] label between two code spans, and a retracted
// artifact registered with a line number or as a folder.
func TestCheckDocsClaimChecksCoverEveryCitationForm(t *testing.T) {
	manifest := func(evidence string) string {
		return `{"schema_version": 1, "repo": "ojas", "claims": [{"id": "conv", "status": "retracted", "summary": "s",
			"evidence": "` + evidence + `", "retracted_reason": "loaded host", "docs": ["docs/status.md"]}]}`
	}
	const summary = "bench/results/2026-11-01-conv/summary.md"
	cases := map[string]struct {
		evidence, doc, want string
	}{
		"multiplication sign":    {summary, "Conv runs at 2.0× the baseline (`claim:conv`).\n", "retracted claim"},
		"label between spans":    {summary, "The `f16` route [V] beats `f32`.\n", "unverified [V]"},
		"evidence with a line":   {summary + ":1", "Conv: `" + summary + "`.\n", "backs retracted claim"},
		"evidence is the folder": {"bench/results/2026-11-01-conv/", "Conv: `" + summary + "`.\n", "backs retracted claim"},
		"shapes are no speedup":  {summary, "The 3×3 conv figures are gone (`claim:conv`).\n", ""},
		"tensor shape in a span": {summary, "Reads the `[V]` row.\n", ""},
	}
	for name, tc := range cases {
		dir := writeCheckDocsRepo(t, map[string]string{
			"bench/claims.json": manifest(tc.evidence),
			summary:             "clean\n",
			"docs/status.md":    tc.doc,
		})
		var out, errb bytes.Buffer
		code := runCheckDocs(dir, &out, &errb)
		if tc.want == "" && code != 0 {
			t.Errorf("%s: exit %d, stderr %q; want 0", name, code, errb.String())
		}
		if tc.want != "" && (code == 0 || !strings.Contains(errb.String(), tc.want)) {
			t.Errorf("%s: exit %d, stderr %q; want a violation naming %q", name, code, errb.String(), tc.want)
		}
	}
}
