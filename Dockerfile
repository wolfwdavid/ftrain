# Linux is required: the experiments deliver SIGTERM / SIGKILL / SIGSTOP to
# individual processes, which Windows cannot do.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy PYTHONUNBUFFERED=1
WORKDIR /work
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen
COPY . .
