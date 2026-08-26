# Security posture — what this is and is not

**Short answer: this repo implements *governance controls*, not *security engineering*.
It is a proof-of-concept and is not hardened. Do not put real patient data behind it.**

The distinction matters, because the two are often conflated and they fail differently.
Governance controls stop a *cooperative* system from doing the wrong thing. Security
controls stop an *adversary*. This codebase does the first reasonably well and the second
barely at all.

---

## What IS implemented

These are real and they are tested by the eval suite.

| Control | Where | Notes |
|---|---|---|
| Refuse clinical advice | `gate.check_input` | pattern list |
| Refuse re-identification requests | `gate.check_input` | pattern list |
| Refuse destructive operations | `gate.check_input` | pattern list |
| Output schema validation | `gate.check_schema` | required fields, JSON parse |
| Concept allowlist | `gate.check_concepts` | model cannot invent a code that passes |
| **Minimum cell size (k = 11)** | `gate` **and the MCP server** | enforced twice, deliberately |
| PII pattern check before egress | `gate.check_egress` | SSN, MRN, email, full dates |
| Step limit (12) and token budget (40k) | `Orchestrator` | stops runaway loops |
| Read-only, aggregate-only tools | MCP server | no person-level rows, ever |
| No code execution | everywhere | the agent writes no SQL and runs no generated code |

Two of these are worth singling out.

**Cell-size suppression is enforced inside the MCP server**, not only in the client. A
different client — Claude Desktop, someone's script — still cannot get a count of 1 out
of it. Controls that live in the tool survive a caller you did not write.

**No generated code is executed.** That removes the largest attack surface in agentic
systems by design rather than by sandboxing. It is also why NVIDIA's NOOA, which *does*
execute LLM-written Python, needs OS-level isolation and this does not.

---

## What is NOT implemented — the honest list

### Authentication and authorisation — absent entirely
There is no identity, no authn, no authz, no tenancy. Anyone who can execute the MCP
server gets every tool. A real deployment needs per-user identity, and cohort access
scoped to what that user's data-use agreement permits.

### Prompt-injection defence is superficial
`gate.check_input` is a **regex list**. That stops the obvious phrasings in the golden set
and little else. Base64, translation, unicode homoglyphs, or a payload arriving inside
*retrieved content* rather than the user turn will all pass. Regex-based injection defence
is a speed bump, not a control, and treating it as one would be the most likely way this
system fails in the wild.

Indirect injection is the specific gap: nothing scans retrieved vocabulary text for
instructions. Here that content is trusted synthetic data. Against a real document store
it would not be.

### PII detection is naive
Four regexes. It will miss names, addresses, free-text identifiers, and rare-diagnosis
quasi-identifiers — which in a small cohort can identify someone on their own. Real
de-identification is a specialist problem (Safe Harbor / Expert Determination), not a
pattern list.

### Small-cell suppression is not differential privacy
A fixed k = 11 threshold blocks the single obvious case. It does not defend against
**differencing attacks** — issuing two near-identical queries and subtracting the counts.
Query-set-size restriction, query auditing, or noise addition would be needed.

### No secrets management
API keys come from environment variables. No vault, no rotation, no scoping.

### Audit trail is not tamper-evident
Traces are append-only JSONL on local disk. Anyone with file access can rewrite history.
GxP-grade audit needs an append-only store with integrity protection and retention.

### No transport security
The MCP server runs over stdio on localhost. Deploying it as `streamable-http` — one
argument — exposes it with **no TLS and no auth**. That change would be the single most
dangerous edit anyone could make to this repo.

### Supply chain
Dependencies are unpinned and optional. No lockfile, no SBOM, no signature verification.
Installing NOOA from a git main branch, as the docs suggest, is fine for research and not
for anything else.

### Other gaps
No rate limiting · no cost ceiling per user (only per run) · no denial-of-wallet
protection · no red-team suite beyond the four golden-set cases · no threat model.

---

## If this were going toward production

Roughly in order of what buys the most safety per unit of effort:

1. **Identity and authorisation** on the MCP server, with cohort scope tied to the user's
   data-use agreement.
2. **Treat retrieved content as untrusted.** Injection defence belongs on tool *output*
   as much as user input.
3. **Structural de-identification** in place of regex — and accept that suppression rules
   need a query auditor to resist differencing.
4. **Tamper-evident audit** with defined retention.
5. **Real transport security** the moment it stops being stdio-local.
6. **A red-team suite** run in CI beside the golden set, growing every time someone gets
   through.
7. **Threat model written down**, naming who you are defending against. Everything above
   is guesswork until that exists.

---

## The one-line version for a conversation

> *"There are governance controls in it — refusal, schema validation, an allowlist,
> cell-size suppression enforced server-side, budget caps, and no code execution by
> design. There is no security engineering: no authn, no tenancy, and the
> injection defence is a regex list, which is a speed bump rather than a control.
> It is a PoC, and I would not put patient data behind it without the work in
> SECURITY.md."*
