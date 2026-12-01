# Security Policy & Threat Model

## What Veil does — and does not — guarantee

Veil is a **risk-reduction and pseudonymization gateway**, not a zero-leakage guarantee and not a legal anonymization substitute:

1. **Residual leakage is non-zero.** On our 5-domain blind evaluation (`blind3`, 1,365 secrets), overall leakage is 6% (0% on checksummed IDs/cards/phones/emails, 7% on names/nicknames, 20% on unlabelled internal IDs and usernames). Always verify residual risk on your own data before relying on it.
2. **Context re-identification.** Masking names alone does not stop an LLM from recognizing well-known entities from context (24/24 real listed companies were identified in our test). Use `sensitive_content` or `local_only_markers` to keep such documents local.
3. **Prompt-injection exfiltration via tool calls.** Veil restores all placeholders in plain text replies (shown to the user), but restricts restoration inside `tool_use` / `tool_calls` arguments:
   - Any string containing a URL whose host is not in `tool_url_hosts` will **not** have placeholders restored.
   - `SECRET`-typed placeholders (passwords, tokens, OTPs) are only restored into tools matching `tool_secret_pattern` (login/fill tools by default).
   - Literal placeholder strings already present in the input (e.g. `[SECRET_1]`) are reserved so newly assigned placeholders do not collide with attacker-guessed IDs.
4. **Fail-closed behavior.** If local NER fails, or uncached input exceeds `local_ner_max_new_chars` (with default `local_ner_overflow: block`), Veil blocks the request instead of silently falling back to rules-only.
5. **Tabular data-as-code (`veil/analyze.py`).** The built-in AST check is a convenience guard, **not a security sandbox**. Run generated code inside a network-isolated container in production.
6. **Demo endpoint (`VEIL_DEMO=1`) and disk cache (`VEIL_LLM_CACHE`).** Both expose plaintext values and are strictly for local demos / offline benchmarks. Never enable them in production.

## Reporting a Vulnerability

Please open a private security advisory on GitHub (Security → Advisories → Report a vulnerability) rather than a public issue. Include a minimal reproduction payload and expected vs. actual behavior.
