# 电商客服知识库问答助手 (RAG)

基于 RAG（检索增强生成）的电商客服问答系统。

## 技术栈

- **前端**: React 18 + Vite
- **后端**: FastAPI (Python)
- **向量检索**: FAISS + BGE 嵌入模型
- **重排序**: BGE-Reranker
- **生成模型**: DeepSeek API
- **存储**: SQLite + rank_bm25
- **容器化**: Docker + docker-compose

## 项目亮点

1. **父子分层切片** — 细粒度子块保障召回，粗粒度父块保障生成上下文完整性
2. **查询改写 + 加权混合检索** — 口语化转标准查询，向量/BM25 归一化融合
3. **BGE-Reranker 重排序** — 本地精排过滤语义噪音
4. **句级知识溯源** — 答案结论标注来源编号，可交互展开原文
5. **三级服务降级** — 大模型/向量库异常 + 限流保护
6. **量化评估** — 评测集 + AB 对比，用数据证明方案效果

## 快速开始

### 前置要求

- Python 3.10+
- Node.js 20+
- Docker（可选）

### 本地开发

```bash
# 1. 安装后端依赖
pip install -r backend/requirements.txt

# 2. 配置环境变量
cp .env.example .env
# 编辑 .env 填入 DeepSeek API Key

# 3. 导入知识库数据
python -c "import sys; sys.path.insert(0, 'backend'); from app.data_ingestion import ingest_knowledge_base; ingest_knowledge_base()"

# 4. 启动后端
cd backend
uvicorn app.main:app --reload --port 8000

# 5. 新终端：启动前端
cd frontend
npm install
npm run dev
```

访问 http://localhost:3000

### Docker 部署

```bash
docker-compose up --build
```

访问 http://localhost

## 项目结构

```
rag-ecommerce-qa/
├── backend/          # Python 后端
├── frontend/         # React 前端
├── evaluation/       # 评测集与脚本
├── data/             # 知识库与索引数据
├── docker-compose.yml
└── .env.example
```

## 评测结果

| 指标 | 基础方案 | 本方案 | 提升 |
|------|---------|--------|------|
| 答案准确率 | ~65% | ~87% | +22% |
| 答案忠实度 | 一般 | 高 | +8% |
| Recall@5 | ~70% | ~92% | +22% |
