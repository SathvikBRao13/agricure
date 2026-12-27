# Contributing to Agri-Cure

Thank you for helping improve open-source crop health tooling for Indian farmers!

## Critical Agricultural Safety Rule
- **Never invent or guess pesticide, fungicide, or fertilizer dosages.**
- Every new condition or treatment entry in `data/seed_data.json` must include:
  - A verifiable `source` (e.g., **ICAR–CPCRI**, **ICAR–IISR**, **ICAR–NRCB**, **KAU**, **UAS**, **CIBRC**).
  - `"verification_needed": true` whenever exact local dilutions or waiting periods require agronomist confirmation.

## How to Contribute
1. Fork the repository and create a feature branch (`git checkout -b feat/my-change`).
2. Keep pull requests focused and small.
3. Verify Python syntax:
   ```powershell
   python -m py_compile backend/main.py ml/*.py ai/*.py
   ```
4. Verify Flutter app:
   ```powershell
   cd app
   flutter analyze
   ```
5. Ensure no API keys, `.env` files, raw datasets, uploads, or `.db` files are committed.
6. Open a Pull Request describing what changed and how you tested it.
