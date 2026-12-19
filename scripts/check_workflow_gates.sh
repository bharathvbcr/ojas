#!/usr/bin/env bash
# Enforce CI workflow security gates on .github/workflows/*.yml|yaml:
#   1. Every non-hosted job (not provably GitHub-hosted ubuntu-*/macos-*/windows-*)
#      must carry an explicit `if:` guard that evaluates to False on untrusted
#      fork `pull_request` `synchronize` events (even with `run-gpu` label).
#   2. Every job granting `id-token: write` on a workflow triggered by
#      `pull_request` / `pull_request_target` must either enforce a same-repo PR
#      guard (`github.event.pull_request.head.repo.full_name == github.repository`)
#      or declare a protected `environment:`.
#   3. In `test.yml`, ephemeral GPU provisioning jobs (`provision-metal-gpu`,
#      `provision-rocm-gpu`) must declare a protected `environment:` and evaluate
#      to False on fork PRs, and ephemeral GPU execution/teardown jobs must
#      evaluate to False on fork PRs while allowing same-repo PRs and main runs.
#
# Invoke: ./scripts/check_workflow_gates.sh [workflows_dir]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
WORKFLOWS_DIR="${1:-$ROOT/.github/workflows}"

python3 - "$WORKFLOWS_DIR" <<'PY'
import pathlib
import re
import sys

HOSTED_PREFIXES = ("macos-", "ubuntu-", "windows-")
SAME_REPO_CLAUSE = (
    "(github.event_name != 'pull_request' || "
    "github.event.pull_request.head.repo.full_name == github.repository)"
)


def indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def is_blank_or_comment(line: str) -> bool:
    t = line.strip()
    return not t or t.startswith("#")


def strip_comment(s: str) -> str:
    quote = None
    prev = " "
    for i, c in enumerate(s):
        if quote is not None:
            if c == quote:
                quote = None
        else:
            if c in ("'", '"'):
                quote = c
            elif c == "#" and prev.isspace():
                return s[:i]
        prev = c
    return s


def unquote(s: str) -> str:
    s = s.strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        return s[1:-1]
    return s


def norm(s: str) -> str:
    return " ".join(s.split())


def split_key(line: str):
    t = line.lstrip()
    if not t:
        return None
    if t[0] in ("'", '"'):
        q = t[0]
        end = t.find(q, 1)
        if end == -1:
            return None
        rest = t[end + 1 :].lstrip()
        if not rest.startswith(":"):
            return None
        return t[1:end], rest[1:].strip()
    if ":" not in t:
        return None
    k, v = t.split(":", 1)
    if " " in k or k.startswith("-"):
        return None
    if v and not v.startswith(" "):
        return None
    return k, v.strip()


def value_of(lines, key_indent: int, inline: str) -> str:
    body = []
    for l in lines[1:]:
        if not l.strip() or indent(l) > key_indent:
            body.append(l)
        else:
            break
    if inline.startswith("|") or inline.startswith(">"):
        return norm(" ".join(body))
    parts = [strip_comment(inline).strip()]
    for l in body:
        if not is_blank_or_comment(l):
            parts.append(strip_comment(l).strip())
    return norm(" ".join(parts))


def matrix_key_values(body, key_name: str):
    """Extract all values assigned to `key_name` inside a job's `strategy.matrix`."""
    in_strategy = False
    strategy_indent = None
    in_matrix = False
    matrix_indent = None
    values = []
    for l in body:
        if is_blank_or_comment(l):
            continue
        ind = indent(l)
        trimmed = l[ind:].strip()
        if not in_strategy:
            kv = split_key(trimmed)
            if kv and kv[0] == "strategy":
                in_strategy = True
                strategy_indent = ind
            continue
        if ind <= strategy_indent:
            break
        if not in_matrix:
            kv = split_key(trimmed)
            if kv and kv[0] == "matrix":
                in_matrix = True
                matrix_indent = ind
            continue
        if ind <= matrix_indent:
            break
        item_line = trimmed[2:].lstrip() if trimmed.startswith("- ") else trimmed
        kv = split_key(item_line)
        if kv and kv[0] == key_name:
            raw = strip_comment(kv[1]).strip()
            if raw.startswith("[") and raw.endswith("]"):
                for elem in raw[1:-1].split(","):
                    e = unquote(elem.strip())
                    if e:
                        values.append(e)
            elif raw:
                values.append(unquote(raw))
    return values


def runs_on_is_hosted(value: str, body=None) -> bool:
    if not value:
        return False
    m = re.fullmatch(r"\$\{\{\s*matrix\.([A-Za-z_][A-Za-z0-9_-]*)\s*\}\}", value.strip())
    if m and body is not None:
        vals = matrix_key_values(body, m.group(1))
        return bool(vals) and all(runs_on_is_hosted(v) for v in vals)
    if "${{" in value:
        return False
    cleaned = re.sub(r"[\[\],\"']", " ", value)
    any_tok = False
    for tok in cleaned.split():
        if tok == "-":
            continue
        ok = any(tok.startswith(p) for p in HOSTED_PREFIXES) and all(
            c.isalnum() or c in "-._" for c in tok
        )
        if not ok:
            return False
        any_tok = True
    return any_tok


def normalize_if_expr(value: str) -> str:
    v = value.strip()
    if len(v) >= 2 and v[0] == '"' and v[-1] == '"':
        v = v[1:-1].strip()
    if v.startswith("${{") and v.endswith("}}"):
        v = v[3:-2].strip()
    return norm(v)


def runs_on_input_name(value: str):
    """If `runs-on` is `${{ inputs.<name> }}` or `${{ fromJSON(inputs.<name>) }}`, return `<name>`."""
    if not value:
        return None
    m = re.fullmatch(
        r"\$\{\{\s*(?:from[Jj][Ss][Oo][Nn]\(\s*)?inputs\.([A-Za-z_][A-Za-z0-9_-]*)(?:\s*\))?\s*\}\}",
        value.strip(),
    )
    return m.group(1) if m else None


def workflow_triggers(text: str) -> set[str]:
    lines = text.splitlines()
    triggers = set()
    for i, line in enumerate(lines):
        if is_blank_or_comment(line) or indent(line) != 0:
            continue
        kv = split_key(line)
        if not kv or kv[0] != "on":
            continue
        clean = strip_comment(kv[1]).strip()
        if clean:
            for t in re.sub(r"[\[\],\"']", " ", clean).split():
                triggers.add(t)
            return triggers
        ti = None
        for nxt in lines[i + 1 :]:
            if is_blank_or_comment(nxt):
                continue
            if indent(nxt) == 0:
                break
            ti = indent(nxt)
            break
        if ti is None:
            return triggers
        for nxt in lines[i + 1 :]:
            if is_blank_or_comment(nxt):
                continue
            if indent(nxt) == 0:
                break
            if indent(nxt) != ti:
                continue
            trimmed = nxt[ti:].strip()
            if trimmed.startswith("-"):
                item = unquote(strip_comment(trimmed[1:]).strip())
                if item:
                    triggers.add(item)
            else:
                tkv = split_key(trimmed)
                if tkv:
                    triggers.add(tkv[0])
        return triggers
    return triggers


def workflow_has_pull_request_trigger(text: str) -> bool:
    return bool(workflow_triggers(text) & {"pull_request", "pull_request_target"})


def workflow_call_input_default(text: str, input_name: str):
    """Extract `on.workflow_call.inputs.<input_name>.default` if present."""
    lines = text.splitlines()
    in_on = False
    in_wc = False
    wc_indent = None
    in_inputs = False
    inputs_indent = None
    in_target = False
    target_indent = None
    for i, line in enumerate(lines):
        if is_blank_or_comment(line):
            continue
        ind = indent(line)
        if not in_on:
            if ind == 0:
                kv = split_key(line)
                if kv and kv[0] == "on" and not strip_comment(kv[1]).strip():
                    in_on = True
            continue
        if ind == 0:
            break
        if not in_wc:
            kv = split_key(line)
            if kv and kv[0] == "workflow_call":
                in_wc = True
                wc_indent = ind
            continue
        if ind <= wc_indent:
            break
        if not in_inputs:
            kv = split_key(line)
            if kv and kv[0] == "inputs":
                in_inputs = True
                inputs_indent = ind
            continue
        if ind <= inputs_indent:
            break
        if not in_target:
            kv = split_key(line)
            if kv and kv[0] == input_name:
                in_target = True
                target_indent = ind
            continue
        if ind <= target_indent:
            break
        kv = split_key(line)
        if kv and kv[0] == "default":
            return unquote(value_of(lines[i:], ind, kv[1]))
    return None


def parse_with_map(lines, with_indent: int) -> dict[str, str]:
    out = {}
    ci = None
    for idx, l in enumerate(lines[1:], start=1):
        if is_blank_or_comment(l):
            continue
        ind = indent(l)
        if ind <= with_indent:
            break
        if ci is None:
            ci = ind
        if ind != ci:
            continue
        kv = split_key(l)
        if kv:
            out[kv[0]] = unquote(value_of(lines[idx:], ind, kv[1]))
    return out


def permissions_grants_id_token_write(lines, perm_indent: int, inline: str) -> bool:
    clean = unquote(strip_comment(inline).strip())
    if clean == "write-all":
        return True
    if clean.startswith("{") and clean.endswith("}"):
        for entry in clean[1:-1].split(","):
            if ":" in entry:
                k, v = entry.split(":", 1)
                if unquote(k.strip()) == "id-token" and unquote(v.strip()) == "write":
                    return True
        return False
    if clean:
        return False
    for l in lines[1:]:
        if is_blank_or_comment(l):
            continue
        if indent(l) <= perm_indent:
            break
        kv = split_key(l)
        if kv and kv[0] == "id-token" and unquote(strip_comment(kv[1]).strip()) == "write":
            return True
    return False


def parse_environment(lines, env_indent: int, inline: str):
    clean = unquote(strip_comment(inline).strip())
    if clean and clean not in ("{}", "null", "~"):
        return clean
    for l in lines[1:]:
        if is_blank_or_comment(l):
            continue
        if indent(l) <= env_indent:
            break
        kv = split_key(l)
        if kv and kv[0] == "name":
            name = unquote(strip_comment(kv[1]).strip())
            if name and name not in ("null", "~"):
                return name
    return None


def parse_jobs(text: str):
    lines = text.splitlines()
    top_id_token_write = False
    for i, line in enumerate(lines):
        if is_blank_or_comment(line) or indent(line) != 0:
            continue
        kv = split_key(line)
        if kv and kv[0] == "permissions":
            top_id_token_write = permissions_grants_id_token_write(lines[i:], 0, kv[1])
            break

    start = None
    for i, line in enumerate(lines):
        if indent(line) == 0:
            kv = split_key(line)
            if kv and kv[0] == "jobs" and not strip_comment(kv[1]).strip():
                start = i
                break
    if start is None:
        return {}

    section = []
    for l in lines[start + 1 :]:
        if is_blank_or_comment(l) or indent(l) > 0:
            section.append(l)
        else:
            break
    job_indent = next((indent(l) for l in section if not is_blank_or_comment(l)), None)
    if job_indent is None:
        return {}

    jobs = {}
    i = 0
    while i < len(section):
        l = section[i]
        head = None
        if not is_blank_or_comment(l) and indent(l) == job_indent:
            kv = split_key(l)
            if kv and not strip_comment(kv[1]).strip():
                head = kv[0]
        if head is None:
            i += 1
            continue
        end = len(section)
        for j in range(i + 1, len(section)):
            if not is_blank_or_comment(section[j]) and indent(section[j]) <= job_indent:
                end = j
                break
        body = section[i + 1 : end]
        pi = next((indent(b) for b in body if not is_blank_or_comment(b)), None)
        hosted = False
        runs_on_inp = None
        uses_ref = None
        with_map = {}
        if_expr = None
        env_name = None
        job_id_token = None
        if pi is not None:
            for n, b in enumerate(body):
                if is_blank_or_comment(b) or indent(b) != pi:
                    continue
                kv = split_key(b)
                if not kv:
                    continue
                key, inline = kv
                if key == "runs-on":
                    val = value_of(body[n:], pi, inline)
                    hosted = runs_on_is_hosted(val, body)
                    runs_on_inp = runs_on_input_name(val)
                elif key == "if":
                    if_expr = normalize_if_expr(value_of(body[n:], pi, inline))
                elif key == "environment":
                    env_name = parse_environment(body[n:], pi, inline)
                elif key == "permissions":
                    job_id_token = permissions_grants_id_token_write(body[n:], pi, inline)
                elif key == "uses":
                    uses_ref = unquote(strip_comment(inline).strip())
                elif key == "with":
                    with_map = parse_with_map(body[n:], pi)
        jobs[head] = {
            "hosted": False if uses_ref else hosted,
            "runs_on_input": runs_on_inp,
            "uses": uses_ref,
            "with": with_map,
            "if": if_expr,
            "environment": env_name,
            "id_token_write": top_id_token_write if job_id_token is None else job_id_token,
        }
        i = end
    return jobs


# Minimal recursive-descent evaluator for GitHub Actions `if:` expressions.
TOKEN_RE = re.compile(
    r"\s*(?:(&&|\|\||==|!=|[(),!])|'([^']*)'|([A-Za-z_][A-Za-z0-9_.*-]*))"
)


def tokenize(expr: str):
    pos = 0
    tokens = []
    while pos < len(expr):
        if expr[pos].isspace():
            pos += 1
            continue
        m = TOKEN_RE.match(expr, pos)
        if not m:
            raise ValueError(f"unexpected token in expression at {pos}: {expr[pos:]!r}")
        if m.group(1) is not None:
            tokens.append(("OP", m.group(1)))
        elif m.group(2) is not None:
            tokens.append(("STR", m.group(2)))
        else:
            tokens.append(("ID", m.group(3)))
        pos = m.end()
    return tokens


def resolve_path(path: str, ctx: dict):
    if path == "true":
        return True
    if path == "false":
        return False
    parts = path.split(".")
    cur = ctx
    for idx, part in enumerate(parts):
        if part == "*":
            if not isinstance(cur, list):
                return []
            rest = parts[idx + 1 :]
            out = []
            for item in cur:
                val = item
                for r in rest:
                    val = val.get(r) if isinstance(val, dict) else None
                out.append(val)
            return out
        if isinstance(cur, dict):
            cur = cur.get(part)
        else:
            return None
    return cur


def eval_if(expr: str, ctx: dict) -> bool:
    if expr is None:
        return True
    tokens = tokenize(expr)
    idx = 0

    def peek():
        return tokens[idx] if idx < len(tokens) else None

    def consume(expected=None):
        nonlocal idx
        tok = peek()
        if expected is not None and (tok is None or tok[1] != expected):
            raise ValueError(f"expected {expected!r}, got {tok!r} in {expr!r}")
        idx += 1
        return tok

    def parse_or():
        val = parse_and()
        while peek() == ("OP", "||"):
            consume("||")
            rhs = parse_and()
            val = bool(val) or bool(rhs)
        return val

    def parse_and():
        val = parse_eq()
        while peek() == ("OP", "&&"):
            consume("&&")
            rhs = parse_eq()
            val = bool(val) and bool(rhs)
        return val

    def parse_eq():
        val = parse_unary()
        while peek() in (("OP", "=="), ("OP", "!=")):
            op = consume()[1]
            rhs = parse_unary()
            val = (val == rhs) if op == "==" else (val != rhs)
        return val

    def parse_unary():
        if peek() == ("OP", "!"):
            consume("!")
            return not bool(parse_unary())
        return parse_primary()

    def parse_primary():
        tok = peek()
        if tok is None:
            raise ValueError(f"unexpected end of expression: {expr!r}")
        if tok == ("OP", "("):
            consume("(")
            val = parse_or()
            consume(")")
            return val
        if tok[0] == "STR":
            consume()
            return tok[1]
        if tok[0] == "ID":
            name = consume()[1]
            if peek() == ("OP", "("):
                consume("(")
                args = []
                if peek() != ("OP", ")"):
                    args.append(parse_or())
                    while peek() == ("OP", ","):
                        consume(",")
                        args.append(parse_or())
                consume(")")
                if name == "always":
                    return True
                if name == "contains":
                    hay, needle = args[0], args[1]
                    if isinstance(hay, list):
                        return needle in hay
                    return str(needle) in str(hay or "")
                raise ValueError(f"unsupported function {name!r} in {expr!r}")
            return resolve_path(name, ctx)
        raise ValueError(f"unexpected token {tok!r} in {expr!r}")

    res = bool(parse_or())
    if idx != len(tokens):
        raise ValueError(f"trailing tokens {tokens[idx:]!r} in {expr!r}")
    return res


def make_ctx(event_name: str, head_repo: str, labels=None, instance_id: str = "i-123"):
    return {
        "github": {
            "event_name": event_name,
            "ref": "refs/heads/main" if event_name == "push" else "refs/pull/42/merge",
            "repository": "bharathvbcr/ojas",
            "event": {
                "action": "synchronize",
                "pull_request": {
                    "head": {"repo": {"full_name": head_repo}},
                    "labels": [{"name": l} for l in (labels or [])],
                },
            },
        },
        "vars": {
            "EPHEMERAL_METAL_RUNNER_ENABLED": "true",
            "EPHEMERAL_ROCM_RUNNER_ENABLED": "true",
            "HAS_METAL_RUNNER": "true",
        },
        "needs": {
            "provision-metal-gpu": {"outputs": {"instance_id": instance_id}},
            "provision-rocm-gpu": {"outputs": {"instance_id": instance_id}},
        },
    }


def check_dir(workflows_dir: pathlib.Path) -> list[str]:
    errors = []
    files = sorted(
        p for p in workflows_dir.iterdir() if p.is_file() and p.suffix in (".yml", ".yaml")
    )
    if not files:
        return [f"no workflow files found in {workflows_dir}"]

    fork_ctx = make_ctx("pull_request", "external-fork/ojas", labels=["run-gpu"])
    same_repo_ctx = make_ctx("pull_request", "bharathvbcr/ojas", labels=["run-gpu"])

    parsed = {}
    for wf in files:
        text = wf.read_text(encoding="utf-8")
        triggers = workflow_triggers(text)
        parsed[wf.name] = {
            "text": text,
            "triggers": triggers,
            "is_reusable_only": triggers == {"workflow_call"},
            "has_pr": bool(triggers & {"pull_request", "pull_request_target"}),
            "jobs": parse_jobs(text),
        }

    def local_reusable_target(uses_ref: str):
        if not uses_ref or not uses_ref.startswith("./.github/workflows/"):
            return None
        name = uses_ref[len("./.github/workflows/") :]
        if "/" in name or name in ("", ".", ".."):
            return None
        return name if name in parsed else None

    def job_is_effectively_hosted(wf_name: str, job: dict) -> bool:
        if job["uses"] is None:
            if job["hosted"]:
                return True
            if parsed[wf_name]["is_reusable_only"] and job["runs_on_input"]:
                default = workflow_call_input_default(
                    parsed[wf_name]["text"], job["runs_on_input"]
                )
                return bool(default) and runs_on_is_hosted(default)
            return False
        target = local_reusable_target(job["uses"])
        if target is None:
            return False
        tinfo = parsed[target]
        if "workflow_call" not in tinfo["triggers"] or not tinfo["jobs"]:
            return False
        for tjob in tinfo["jobs"].values():
            if tjob["uses"] is not None:
                return False
            if tjob["hosted"]:
                continue
            if tjob["runs_on_input"]:
                inp = tjob["runs_on_input"]
                eff = (
                    job["with"][inp]
                    if inp in job["with"]
                    else workflow_call_input_default(tinfo["text"], inp)
                )
                if eff and runs_on_is_hosted(eff):
                    continue
            return False
        return True

    def job_grants_id_token_write(job: dict) -> bool:
        if job["id_token_write"]:
            return True
        target = local_reusable_target(job["uses"])
        if target is None:
            return False
        return any(tjob["id_token_write"] for tjob in parsed[target]["jobs"].values())

    for wf in files:
        info = parsed[wf.name]
        has_pr = info["has_pr"]
        jobs = info["jobs"]
        for jid, job in jobs.items():
            if not job_is_effectively_hosted(wf.name, job):
                if job["if"] is None:
                    errors.append(f"{wf.name}:{jid}: non-hosted job missing if: guard")
                else:
                    try:
                        if eval_if(job["if"], fork_ctx):
                            errors.append(
                                f"{wf.name}:{jid}: non-hosted job runs on fork pull_request with run-gpu"
                            )
                    except ValueError as exc:
                        errors.append(f"{wf.name}:{jid}: failed to evaluate non-hosted if: {exc}")

            if has_pr and job_grants_id_token_write(job):
                env_ok = job["environment"] is not None
                expr_blocks_fork = False
                if job["if"] is not None:
                    try:
                        expr_blocks_fork = not eval_if(job["if"], fork_ctx)
                    except ValueError as exc:
                        errors.append(f"{wf.name}:{jid}: failed to evaluate id-token if: {exc}")
                if not env_ok and not expr_blocks_fork:
                    errors.append(
                        f"{wf.name}:{jid}: pull_request workflow job with id-token: write must enforce same-repo PR guard or declare a protected environment"
                    )

        if wf.name == "test.yml":
            for jid in ("provision-metal-gpu", "provision-rocm-gpu"):
                if jid not in jobs:
                    errors.append(f"test.yml: missing expected job {jid}")
                    continue
                if jobs[jid]["environment"] is None:
                    errors.append(f"test.yml:{jid}: provisioning job must declare a protected environment")
                if eval_if(jobs[jid]["if"], fork_ctx):
                    errors.append(f"test.yml:{jid}: provisioning job must evaluate to False on fork PR")
                if not eval_if(jobs[jid]["if"], same_repo_ctx):
                    errors.append(f"test.yml:{jid}: provisioning job must evaluate to True on same-repo PR with run-gpu")

            for jid in ("macos-metal-gpu", "rocm-hip-gpu"):
                if jid not in jobs:
                    errors.append(f"test.yml: missing expected job {jid}")
                    continue
                if eval_if(jobs[jid]["if"], fork_ctx):
                    errors.append(f"test.yml:{jid}: GPU job must evaluate to False on fork PR")
                if not eval_if(jobs[jid]["if"], same_repo_ctx):
                    errors.append(f"test.yml:{jid}: GPU job must evaluate to True on same-repo PR with run-gpu")

            for jid in ("teardown-metal-gpu", "teardown-rocm-gpu"):
                if jid not in jobs:
                    errors.append(f"test.yml: missing expected job {jid}")
                    continue
                if jobs[jid]["environment"] is not None:
                    errors.append(f"test.yml:{jid}: teardown job must not block cleanup on manual environment approval")
                if eval_if(jobs[jid]["if"], fork_ctx):
                    errors.append(f"test.yml:{jid}: teardown job must evaluate to False on fork PR")
                if not eval_if(jobs[jid]["if"], same_repo_ctx):
                    errors.append(f"test.yml:{jid}: teardown job must evaluate to True on same-repo PR with instance_id")

    return errors


workflows_dir = pathlib.Path(sys.argv[1])
errs = check_dir(workflows_dir)
if errs:
    for e in errs:
        print(f"check_workflow_gates: {e}", file=sys.stderr)
    sys.exit(1)
print(f"check_workflow_gates: ok ({workflows_dir})")
PY
