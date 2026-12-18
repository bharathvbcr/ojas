# Security Policy

## Supported Versions

Security fixes are applied to the latest minor release line of the `ojas`
workspace.

| Version | Supported |
| --- | --- |
| `0.1.x` | Yes |
| `< 0.1.0` | No |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues,
pull requests, or discussions.

Instead, report vulnerabilities privately through GitHub's
[Private Vulnerability Reporting](https://github.com/bharathvbcr/ojas/security/advisories/new)
feature on this repository.

When submitting a report, please include:

- A clear description of the vulnerability and its potential impact.
- Affected crate(s) or FFI surface (for example `ojas-io` safetensors/checkpoint
  parsing, `ojas-capi` wire decoding, `ojas-gusset-engine` C-ABI boundary, or
  `go/` cgo bindings).
- Minimal reproduction steps or a proof-of-concept input.
- Version or commit SHA where the issue was observed.

## Response Process

- We aim to acknowledge receipt of private reports within 5 business days.
- Once confirmed, we will work on a fix and coordinate a release and advisory
  before public disclosure.
- Please allow reasonable time for remediation before publicly disclosing
  details of the vulnerability.
