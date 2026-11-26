# Two flavours:
#   docker build -t triage .                         light: rules, verification, TF-IDF manual search
#   docker build -t triage-ml --build-arg ML=1 .     + PyTorch (CPU), Hugging Face, second-opinion classifier
FROM python:3.12-slim
ARG ML=0
WORKDIR /app
COPY requirements.txt requirements-ml.txt ./
RUN pip install --no-cache-dir -r requirements.txt && \
    if [ "$ML" = "1" ]; then \
      pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu && \
      pip install --no-cache-dir -r requirements-ml.txt ; \
    fi
COPY . .
# The fine-tuned classifier is trained at build time when ML=1 (5 seeds, about 20 minutes on CPU).
RUN if [ "$ML" = "1" ]; then python -m evaluation.train_classifier; fi
EXPOSE 8000
# Inside a container the server must listen on all interfaces.
CMD ["python", "-c", "import uvicorn, web; uvicorn.run(web.app, host='0.0.0.0', port=8000)"]
