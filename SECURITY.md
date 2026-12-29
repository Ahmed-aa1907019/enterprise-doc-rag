# Security Policy

## Supported versions

The latest code on the `main` branch is supported. Please update before reporting an issue.

## Reporting a vulnerability

If you find a security problem — for example prompt-injection bypasses, path traversal, unsafe file handling, or secret exposure — please do not open a public issue with exploit details.

Instead, contact the maintainer privately through GitHub (profile: https://github.com/Ahmed-aa1907019) with:

- a short description of the issue and its impact,
- steps to reproduce it using synthetic documents only,
- the affected endpoint or file, if known.

Please never include real API keys or private documents in a report.

## Security notes for self-hosting

- Keep `GEMINI_API_KEY` in `.env` or your secret manager; never commit it.
- The service is designed for trusted internal use. Put it behind your own authentication and network controls before exposing it beyond localhost.
- Uploaded PDFs are treated as untrusted input: they are validated, size-limited, and fenced as untrusted context in prompts.
