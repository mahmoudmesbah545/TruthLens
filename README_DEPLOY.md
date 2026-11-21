# TruthLens - Public Deployment Template

This is the minimal project skeleton, NOT a working model by itself.

## Copy required trained artifacts from your Windows project
- `E:\TruthLens-Model\models\truthlens_text.pkl` -> `models/truthlens_text.pkl`
- `E:\TruthLens-Model\results\welfake\metrics.json` -> `results/welfake/metrics.json`

## Keep these structure rules
- `scripts/app_truthlens_premium.py` imports `train_truthlens.py` from the same `scripts/` directory.
- Model loads from `models/truthlens_text.pkl` relative to repository root.
- No need to upload the full WELFake CSV or train on the host.
- The model artifact is sensitive to scikit-learn/joblib version compatibility. For reliability, pin to the locally working versions from `python -m pip freeze` rather than depending on unpinned packages forever.
- Do not upload `.venv`, API keys, personal files, or untrusted pickle files.

## Local test
`python -m pip install -r requirements.txt`
`python -m streamlit run scripts/app_truthlens_premium.py`

## Deploy publicly
1. Create a new GitHub repository and upload the contents of this folder including the two user-supplied artifacts above.
2. For models too large for standard GitHub uploads, use Git LFS. Check GitHub and Streamlit documentation.
3. Open https://share.streamlit.io/ and connect GitHub.
4. Select repo/branch and `scripts/app_truthlens_premium.py` as main file.
5. Choose Python 3.11 if supported, deploy, inspect logs, test on a separate device.

Benchmark limitations: reported WELFake accuracy is not real-world fact-checking accuracy.
