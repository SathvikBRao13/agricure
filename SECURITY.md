# Security & Agricultural Safety Policy

## Secrets & Credentials
- Never commit API keys (`GEMINI_API_KEY`, `GOOGLE_API_KEY`, Firebase keys, etc.) or `.env` files.
- Always use environment variables (see `.env.example`).
- Error messages in `ml/gemini_vision.py` redact secret tokens before logging.

## Agricultural Safety Disclaimer
Agri-Cure is **decision-support software**, not a licensed agronomic prescription.
- Treatments are strictly grounded in structured records referencing ICAR / CPCRI / IISR / NRCB / state agricultural university guidelines.
- Entries marked `verification_needed: true` must be verified against official CIBRC product labels or a local **Krishi Vigyan Kendra (KVK)** agronomist before chemical application.

## Reporting Security Issues
Please open a private security advisory on GitHub (or avoid posting sensitive credentials/details in public issues).
