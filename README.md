# 📚 RAG-AI 智能文档助手 (RAG-AI Assistant)

基于本地大语言模型 API 与双路混合检索（Hybrid Search）构建的任意 PDF 智能问答系统。支持终端交互与 Streamlit 网页端可视化部署，致力于解决长篇PDF阅读难、大模型生成内容易产生“幻觉”的痛点。

## 🌟 核心特性 (Features)

- **📄 鲁棒的 PDF 解析**：使用 `PyMuPDF` 提取文本，相比传统工具极大减少了单词粘连和乱码问题，保留文本原始结构。
- **🧠 双路混合检索 (Hybrid Search)**：结合 **向量语义检索**（SentenceTransformer）与 **BM25 关键词检索**，既懂用户的“言外之意”，又能精准定位“专有名词/公式/作者名”。
- **⚖️ RRF 倒数排名融合**：使用业界标准的 RRF (Reciprocal Rank Fusion) 算法融合两路检索得分，解决不同量纲得分无法直接相加的问题，大幅提升召回准确率。
- **🛡️ 溯源与防幻觉**：严格约束大模型（DeepSeek）仅基于检索到的【参考资料】作答，并在网页端提供“点击查看原文依据”的下拉面板，做到生成结果 100% 可溯源。
- **💬 多轮记忆对话**：支持携带历史上下文，实现连续追问。
- **🎨 极速前端部署**：使用 `Streamlit` 搭建交互式 Web 界面，无需编写前端代码即可实现丝滑的类 ChatGPT 体验。

## 🛠️ 技术栈 (Tech Stack)

- **核心语言**：Python 3.10+
- **文档解析**：PyMuPDF (fitz)
- **文本向量化**：SentenceTransformers (`all-MiniLM-L6-v2`)
- **稀疏检索**：rank-bm25
- **大语言模型**：DeepSeek API (兼容 OpenAI SDK)
- **Web 框架**：Streamlit

## 📂 目录结构 (Structure)

```text
RAG_Project/
├── app.py                 # 带图形界面的 Streamlit 网页版入口
├── rag_industry.py        # 纯终端命令行运行的核心逻辑脚本
├── requirements.txt       # 依赖包列表
├── README.md              # 项目说明文档
└── your_pdf_file.pdf      # 测试用 PDF 文件
