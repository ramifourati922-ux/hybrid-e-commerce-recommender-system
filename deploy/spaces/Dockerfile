FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
WORKDIR /home/user/app
COPY requirements.txt .
RUN pip install --no-cache-dir --timeout 120 --retries 10 -r requirements.txt
COPY --chown=user . .
RUN chown user:user .
USER user
ENV PYTHONPATH=src RECSYS_ROOT=/home/user/app RECSYS_BUNDLE=app/demo_bundle
# Fetch the 135 MB text encoder at build time, not at each cold start
RUN python -c "from recsys.data.download import main; main(encoder_only=True)"
EXPOSE 7860
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=7860", "--server.headless=true"]
