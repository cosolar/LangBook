# 对应章节：第 53 章 容器化与云平台部署
# 构建：docker build -f examples/07_engineering/Dockerfile -t langbook-examples .
# 运行：docker run --rm -p 8000:8000 --env-file examples/.env langbook-examples

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# 先装依赖再拷代码：改代码不会让依赖层失效
COPY examples/requirements.txt ./examples/requirements.txt
RUN pip install --no-cache-dir -r examples/requirements.txt

COPY examples/ ./examples/

WORKDIR /app/examples/07_engineering

EXPOSE 8000

# 单进程便于看日志；上生产用 gunicorn -k uvicorn.workers.UvicornWorker 多 worker
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
