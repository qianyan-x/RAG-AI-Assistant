# 🤖 RAG-AI 智能文档助手 (RAG-AI Assistant)

基于大语言模型 API 与双路混合检索（Hybrid Search）构建的智能 PDF 问答系统。支持终端交互与 Streamlit 网页端可视化部署，致力于解决长篇文档阅读难、大模型生成内容易产生“幻觉（Hallucination）”的痛点。**系统不局限于学术论文，支持任意 PDF 格式文档的解析与问答。**

## 🌟 核心特性 (Core Features)

- **📄 工业级 PDF 解析 (Robust PDF Parsing)**：使用 `PyMuPDF` 提取文本，并配合正则表达式进行数据清洗（去除隐形乱码等），极大减少了传统工具的单词粘连问题，并支持提取 PDF 中的表格数据。
- **🧠 双路混合检索 (Hybrid Search)**：结合 **向量语义检索 (Dense Retrieval)** 与 **BM25 关键词检索 (Sparse Retrieval)**，既懂用户的“言外之意”，又能精准定位“专有名词/公式/作者名”。
- **⚖️ RRF 倒数排名融合 (Reciprocal Rank Fusion)**：使用业界标准的 RRF 算法融合两路检索得分，解决不同量纲得分无法直接相加的问题，大幅提升召回准确率（Recall）。
- **🌍 多语言跨模态检索 (Multilingual)**：采用 `paraphrase-multilingual-MiniLM-L12-v2` 多语言模型，完美支持“中文提问、英文文献回答”或“英文提问、中文文献回答”，打破语言壁垒。
- **🛡️ 溯源与防幻觉 (Attribution & Anti-Hallucination)**：严格约束大模型（DeepSeek）仅基于检索到的【参考资料】作答，并在网页端提供“点击查看原文依据”的下拉面板，做到生成结果 100% 可溯源。
- **🏗️ 面向对象重构 (OOP Architecture)**：摒弃“面条式”单文件代码，将系统解耦为 `PDFProcessor`、`HybridRetriever`、`DeepSeekClient` 三大核心类，代码结构清晰，极易扩展。

## 🛠️ 技术栈 (Tech Stack)

- **核心语言**：Python 3.10+
- **文档解析**：PyMuPDF (fitz)
- **文本向量化**：SentenceTransformers (`paraphrase-multilingual-MiniLM-L12-v2`)
- **稀疏检索**：rank-bm25
- **大语言模型**：DeepSeek API (兼容 OpenAI SDK)
- **Web 框架**：Streamlit

## 📂 目录结构 (Directory Structure)

```text
RAG-AI-Assistant/
├── core/                  # 核心重构模块
│   ├── pdf_processor.py   # PDF 解析与切分
│   ├── retriever.py       # 双路混合检索引擎
│   ├── llm_client.py      # 大模型生成客户端
│   └── config.py          # 参数配置
├── legacy/                # 早期单文件版本（归档）
├── app.py                 # Streamlit 网页版入口
├── main.py                # 终端版入口
├── requirements.txt       # 依赖包列表
└── README.md              # 项目说明文档
