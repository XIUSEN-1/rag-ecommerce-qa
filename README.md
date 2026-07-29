# 🛒 电商客服 RAG 问答系统

> 基于 RAG（检索增强生成）的智能电商客服助手 | 简历项目 | 目标：展示 RAG 全链路工程能力

[![CI](https://github.com/your-username/rag-ecommerce-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/your-username/rag-ecommerce-qa/actions/workflows/ci.yml)

---

## 📊 核心指标

| 指标 | 数值 | 说明 |
|:----|:----:|:----|
| LLM 判分通过率 | **96.4%** | 200 题评测，DeepSeek 作为 Judge |
| 幻觉率 | **0.5%** | 仅 1/196 题出现编造内容 |
| 平均响应时间 | **3.1s** | 端到端（含 DeepSeek API 生成） |
| 缓存命中响应 | **25ms** | LRU 热点缓存 |
| 投诉安抚率 | **92%** | 两级话术成功率 |
| GPU 加速 | **16.5x** | BGE 嵌入 RTX 4060 |

---

## 🏗️ 系统架构

```
用户 (浏览器)
     │  HTTP POST /api/chat (SSE 流式)
     ▼
┌──────────────────────────────────────────────┐
│              FastAPI 后端                      │
│                                                │
│  ① 热点缓存 (LRU 20槽)     ← 重复问题 25ms 返回  │
│  ② 查询改写 (AsyncOpenAI)  ← 口语化→标准化       │
│  ③ 混合检索                                     │
│     ├─ FAISS 向量检索 (BGE-large-zh)            │
│     └─ BM25 关键词检索 (rank_bm25)              │
│     → 加权融合 (0.6 向量 + 0.4 BM25)             │
│  ④ BGE-Reranker 精排    ← CrossEncoder 重排序   │
│  ⑤ 兜底判断                                      │
│     ├─ 检索充足 → 正常回答                        │
│     ├─ 检索不足 → LLM 自然回应 + 对话历史          │
│     ├─ 投诉 → 两级话术 (安抚 → 升级工单)           │
│     └─ 转人工 → 硬兜底模板                        │
│  ⑥ DeepSeek API 流式生成  ← SSE 逐 token 输出     │
│  ⑦ 活动信息注入 ← 管理后台设置当前活动              │
└──────────────────┬───────────────────────────┘
                   │
┌──────────────────▼───────────────────────────┐
│              数据层                            │
│  SQLite (会话/消息/反馈/活动)                  │
│  FAISS 向量索引 (5649 子块, 1024维)            │
│  知识库 Markdown (8 文档, 1881 父块)            │
└──────────────────────────────────────────────┘
```

---

## ✨ 核心技术特性

### 1. 父子分层切片
子块 200 字符用于检索匹配，父块 500 字符用于生成上下文。细粒度召回 + 完整上下文。

### 2. 混合检索 (FAISS + BM25)
向量检索捕捉语义，BM25 弥补长尾关键词，加权融合提升召回率。

### 3. BGE-Reranker 精排
CrossEncoder 对检索结果逐对打分，过滤语义噪音，提升 Top-K 准确率。

### 4. 两级投诉话术
```
第一次投诉 → LLM 安抚话术（迂回、了解情况）
第二次投诉 → 工单升级（客服专员联系）
```
避免一步到位给电话激怒用户，提升用户体验。

### 5. 促销活动注入
管理后台设置当前活动文案 → 自动注入 Prompt 顶部 → AI 回答时优先推荐。

### 6. 三级服务降级
```
Level 1: FAISS + BM25 混合检索 + Reranker
Level 2: BM25 单独检索（FAISS 不可用时）
Level 3: 限流保护（429）+ 全局异常兜底（503）
```

### 7. GPU 加速
RTX 4060 8GB | CUDA 12.4 | BGE 嵌入 16.5x | Reranker 18.7x

### 8. 管理后台
📊 概览 | 📚 知识库浏览 | 🔍 检索测试 | 📋 会话溯源 | 👍 反馈统计 | 🏷️ 活动管理

---

## 🚀 快速开始

### 前置要求
- Python 3.10+
- Node.js 20+
- DeepSeek API Key

### 本地运行

```bash
# 1. 克隆
git clone https://github.com/your-username/rag-ecommerce-qa.git
cd rag-ecommerce-qa

# 2. 后端
pip install -r backend/requirements.txt
cp .env.example .env   # 填入 DEEPSEEK_API_KEY

# 3. 导入知识库
python -c "import sys; sys.path.insert(0, 'backend'); from app.data_ingestion import ingest_knowledge_base; ingest_knowledge_base()"

# 4. 启动后端
cd backend && uvicorn app.main:app --port 8000

# 5. 新终端：启动前端
cd frontend && npm install && npm run dev
```

访问 **http://localhost:5173** | 管理后台 **http://localhost:5173/admin.html?key=admin123**

### Docker 部署
```bash
docker-compose up --build
```

---

## 📂 项目结构

```
rag-ecommerce-qa/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI 入口 + 路由
│   │   ├── chat_service.py       # RAG 编排核心
│   │   ├── generator.py          # DeepSeek 流式生成 + 活动注入
│   │   ├── retriever.py          # FAISS + BM25 混合检索
│   │   ├── reranker.py           # BGE-Reranker 精排
│   │   ├── embedding.py          # BGE 嵌入 (GPU加速)
│   │   ├── query_rewriter.py     # 查询改写 (AsyncOpenAI)
│   │   ├── fallback.py           # 兜底策略
│   │   ├── degradation.py        # 三级降级中间件
│   │   ├── data_ingestion.py     # 知识库导入管线
│   │   ├── config.py             # 配置管理
│   │   ├── model_utils.py        # 模型路径解析
│   │   └── logging_config.py     # 日志框架
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/           # React 组件
│   │   ├── hooks/                # 自定义 Hooks
│   │   └── api/                  # SSE 客户端
│   └── public/admin.html         # 管理后台
├── evaluation/                   # 200 题评测集
├── data/                         # 知识库数据
└── docker-compose.yml
```

---

## 🧪 评测结果

200 题全面评测，覆盖 8 大类别：

| 类别 | 题数 | 通过率 | 平均延迟 |
|:----:|:----:|:------:|:--------:|
| 退换货 | 25 | 96% | 3.5s |
| 物流 | 25 | 96% | 2.9s |
| 支付退款 | 25 | 96% | 3.5s |
| 商品咨询 | 25 | 96% | 2.9s |
| 促销活动 | 25 | 96% | 2.9s |
| 边界场景 | 25 | 96% | 3.0s |
| 投诉转人工 | 25 | 92% | 3.2s |
| 多轮对话 | 25 | 92% | 3.2s |

**幻觉率仅 0.5%**（196 题中仅 1 题出现编造）

---

## 🖼️ 界面展示

### 用户聊天界面
![聊天界面](docs/screenshots/chat_interface.jpeg)

### 管理后台
![管理后台概览](docs/screenshots/admin_overview.jpeg)
![检索测试](docs/screenshots/admin_search.jpeg)
![会话溯源](docs/screenshots/admin_session.jpeg)
![反馈统计](docs/screenshots/admin_feedback.jpeg)
![活动管理](docs/screenshots/admin_promotion.jpeg)

---

## 🛠️ 技术栈

| 层次 | 技术 | 选型理由 |
|:----|:----|:---------|
| 前端 | React 18 + Vite | 大厂主流，面试加分 |
| 后端 | Python FastAPI | 异步 SSE 流式支持 |
| 嵌入 | BAAI/bge-large-zh-v1.5 | 中文最优、免费本地部署 |
| 精排 | BGE-Reranker | 语义重排序提升准确率 |
| 生成 | DeepSeek API | 成本低、中文能力强 |
| 向量库 | FAISS (IndexFlatIP) | 本地轻量，无额外服务 |
| 关键词 | BM25 (rank_bm25) | 弥补向量检索长尾问题 |
| 数据库 | SQLite (WAL模式) | 零配置，够用 |
| 容器化 | Docker + docker-compose | 工程化交付标准 |
