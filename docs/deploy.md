# Deploying the demo

The repository contains everything the demo needs: `app/demo_bundle` (150 anonymised customers, 6,000 products,
11 MB), `app/requirements.txt` and `packages.txt`. The text encoder (135 MB) is downloaded at the first start.

The bundle includes product titles, descriptions and image links from Amazon Reviews 2023, a dataset with no
stated licence. It is published for research and education only.

## Streamlit Community Cloud (free)

1. Sign in to https://share.streamlit.io with GitHub and click **Create app**, then deploy from GitHub.
2. Fill in:
   - Repository: `ramifourati922-ux/hybrid-e-commerce-recommender-system`
   - Branch: `main`
   - Main file path: `app/streamlit_app.py`
   - **Advanced settings → Python version: 3.11**. No secrets are needed.
3. Click **Deploy**. The first start takes several minutes.

The demo peaked at 758 MB of memory in a container limited to 1 GB. The platform documents 690 MB to 2.7 GB per app.
Free apps go to sleep when nobody uses them, and wake up on the next visit.

## Hugging Face Spaces (paid)

Hugging Face now requires a PRO subscription to host Docker Spaces, which Streamlit apps need there.
`uv run python tasks.py space` assembles the folder in `artifacts/space`, then:

```bash
uvx --from huggingface_hub hf auth login
uvx --from huggingface_hub hf upload YOUR_USER/YOUR_SPACE artifacts/space . --repo-type space
```

## Refreshing the demo

After retraining, run `uv run python tasks.py demo` and commit `app/demo_bundle`.
