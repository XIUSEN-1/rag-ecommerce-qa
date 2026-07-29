FROM python:3.10-slim

# 创建非 root 用户
RUN groupadd -r rag && useradd -r -g rag -d /app -s /bin/false rag

WORKDIR /app

# 先复制依赖文件以利用 Docker 缓存
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制应用代码
COPY . .

# 确保数据目录存在且可写
RUN mkdir -p /app/data && chown -R rag:rag /app

# 切换到非 root 用户运行
USER rag

EXPOSE 8000

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
