# CPU image that reruns the benchmark and the notebook.
# The dataset is not copied in: mount it at /work/data/dataset_v2.
FROM python:3.11-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.8 /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 && rm -rf /var/lib/apt/lists/*
WORKDIR /work
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev
COPY notebooks ./notebooks
COPY tests ./tests
ENV HF_HOME=/work/.cache/huggingface
CMD ["sh", "-c", "uv run csasr run && uv run csasr report && uv run jupyter nbconvert --to notebook --execute --inplace notebooks/assessment.ipynb"]
