# Deploying the demo to Hugging Face Spaces

Streamlit apps run on Spaces through the **Docker** SDK (the built-in Streamlit SDK was retired in 2025).

**Before publishing:** the folder contains product titles, descriptions and image links from Amazon Reviews 2023,
a dataset with no stated licence. Decide whether you are comfortable making that extract public. A private Space
is an option.

1. Build the folder: `uv run python tasks.py demo space`. The result is in `artifacts/space` (about 11 MB).
2. Create a Space at https://huggingface.co/new-space. Choose **Docker**, then **Blank**, and the free CPU hardware.
   Check the current free tier on that page.
3. Create a write token in your Hugging Face settings, then log in. The token is typed at the prompt:
   ```bash
   uvx --from huggingface_hub hf auth login
   ```
4. Upload, with your own user and Space names:
   ```bash
   uvx --from huggingface_hub hf upload YOUR_USER/YOUR_SPACE artifacts/space . --repo-type space
   ```
5. The Space builds its image and downloads the 135 MB text encoder once. Follow progress in the **Logs** tab.
6. Add the link to the README.

To test the image first, with Docker running:
`docker build -t recsys-space artifacts/space`, then
`docker run -p 127.0.0.1:7860:7860 recsys-space`, and open http://127.0.0.1:7860.
