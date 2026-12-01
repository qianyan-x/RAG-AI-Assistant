import os
# 国内镜像防断网
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import streamlit as st
# '''
# Streamlit库：专门用来快速搭建数据应用/Web界面的Python框架
#     核心特点：不用写 HTML/CSS/JS，纯 Python 就能做交互式 Web 界面
#     典型用途：数据看板、机器学习 demo、RAG 聊天界面、内部工具
# '''
import re
import pymupdf
import numpy as np
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from rank_bm25 import BM25Okapi


# ================= 1. 页面设置 =================
# 重点：st.set_page_config() 必须是整个脚本中第一个 Streamlit 命令。如果它前面已经有 st.xxx() 调用，会报错
st.set_page_config(page_title="AI 论文阅读助手", page_icon="📚", layout="wide")#通常放在import之后、所有界面代码之前
st.title("📚 工业级 RAG 论文阅读助手")#主标题
st.caption("基于 PyMuPDF + 混合检索 + DeepSeek 大模型")#副标题/说明，显示一行灰色小字
# '''
# page_title="AI 论文阅读助手":浏览器标签页上显示的标题（不是页面内的大标题）
# page_icon="📚":浏览器标签页上的小图标（favicon），可以是 emoji 或图片路径
# layout="wide":页面布局："centered"（默认，内容居中、较窄）或 "wide"（内容占满整屏宽度）'''

# ================= 2. 侧边栏配置 =================
# '''
# with st.sidebar: 是 Streamlit 的上下文管理器。缩进在它里面的所有 st.xxx() 组件，都会自动排布到左侧边栏，而不是主区域。
#                  这是 Streamlit 组织界面的核心方式。
# '''
with st.sidebar:
    #st.header("⚙️ 配置区"):侧边栏里的一级标题（比 st.title 小，相当于 <h2>）
    st.header("⚙️ 配置区")
    # 在网页上输入 API Key，更安全
    # '''
    # st.text_input(...):渲染一个文本输入框，返回用户输入的内容（字符串）
    #                    "请输入 DeepSeek API Key":输入框上方的标签文字
    #                    type="password":密码模式——输入内容显示为圆点 ••••，防止旁人偷看
    # '''
    api_key = st.text_input("请输入 DeepSeek API Key", type="password")

    st.markdown("---")  #渲染一条水平分割线（Markdown 语法）
    # '''
    # st.file_uploader(...)	文件上传控件，返回一个上传文件对象（或 None）
    # "请上传 PDF 文件"	上传控件的提示文字
    # type=["pdf"]	限制文件类型，只允许 .pdf，其他类型会被拒绝
    # '''
    uploaded_file = st.file_uploader("请上传 PDF 文件", type=["pdf"])
    # '''
    # 清空对话按钮（重点：状态管理）
    #   st.button("...")	渲染一个按钮，被点击时返回 True，否则 False
    # '''
    if st.button("清空对话记录"): #只有点击那一刻才执行里面的代码
        st.session_state.messages = []  #把会话状态里的消息列表清空
        st.rerun()  #强制重新运行整个脚本，让界面立刻刷新成"无对话"状态

    st.markdown("---")  # 加一条分割线隔开
    st.markdown("### 👋 使用指南")   #Markdown 三级标题（### = <h3>）
    # st.info是Streamlit的提示框组件，同类还有：
    # st.success(...)：绿色成功框
    # st.warning(...)：黄色警告框
    # st.error(...)：红色错误框
    # 用info展示使用指南，视觉上是蓝色框，比较柔和，适合放说明性内容。
    # Markdown 语法：**粗体**、*斜体*
    st.info("""
       **1.** 在左侧输入你的 DeepSeek API Key。

       **2.** 上传你要阅读的 PDF 论文。

       **3.** 在下方输入框提问。

       *AI 将严格基于原文给出带溯源依据的回答。*
       """)

# ================= 3. 核心处理逻辑 =================
# '''
# @st.cache_resource 装饰器（网页版的核心优化）
#     作用：把函数的返回值缓存在内存里。Streamlit 每次交互都会重跑整个脚本，
#          如果没有这个装饰器，你每问一个问题，它都会重新解析一遍 PDF、重新加载模型、
#          重新建索引——这要花十几秒甚至几分钟，完全没法用。
#     原理：加上这个装饰器后，只要传入的 file_bytes（参数）没变，Streamlit 就会直接返回上次算好的结果，秒回。
#     show_spinner="..."：第一次真正执行这个函数时，网页上会显示一个转圈圈的加载提示，并显示你写的文字“正在解析 PDF 并构建知识库...”。
#     cache_resource 专门用于缓存全局资源（如模型、数据库连接、大索引）。
# '''
@st.cache_resource(show_spinner="正在解析 PDF 并构建知识库...")
def process_pdf(file_bytes):
    # 读取 PDF
    doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    all_text = ""
    for page in doc:
        all_text += page.get_text("text") + "\n"

    # ================= 🚨 新增：正则清洗！！！ =================
    # 1. 把 <EOS>、<pad> 这种乱码标记直接删掉
    all_text = re.sub(r'<[^>]+>', '', all_text)
    # 2. 把连续的换行和空格压缩成一个空格（让文本变连贯）
    all_text = re.sub(r'\s+', ' ', all_text)
    # ====================================================

    # 滑动窗口切分
    def split_text(text, chunk_size=500, overlap=50):
        paragraphs = text.split('\n')
        chunks = []
        current_chunk = ""
        for p in paragraphs:
            if len(current_chunk) + len(p) <= chunk_size:
                current_chunk += p + " "
            else:
                if current_chunk: chunks.append(current_chunk.strip())
                current_chunk = current_chunk[-overlap:] + p + " "
        if current_chunk: chunks.append(current_chunk.strip())
        return chunks

    docs = split_text(all_text)

    # 加载模型 (注意：如果你的本地路径是 D:\my_multi_model，请保持那个绝对路径)
    model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
    doc_vectors = model.encode(docs)

    # 构建 BM25
    tokenized_docs = [doc.lower().split(" ") for doc in docs]
    bm25 = BM25Okapi(tokenized_docs)

    return docs, model, doc_vectors, bm25


# ================= 4. 界面主逻辑 =================
#这段是 Streamlit 网页版的界面主逻辑，负责把左侧的配置、中间的聊天记录、用户的输入以及后端的检索生成逻辑全部串联起来。
# 初始化聊天记录
#只在“第一次”打开网页时初始化一个空列表；后续的任何交互，都绝不清空它，保住历史记录。
if "messages" not in st.session_state:
    st.session_state.messages = []

# 遍历历史聊天记录
for message in st.session_state.messages:
    # st.chat_message(role)渲染成聊天气泡（user是右边，assistant 是左边）。
    # st.markdown()负责把文字画出来。
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 只有当上传了文件，且输入了 Key 时，才允许提问
if uploaded_file is not None and api_key:
    # 缓存处理 PDF
    file_bytes = uploaded_file.read()
    docs, model, doc_vectors, bm25 = process_pdf(file_bytes)

    # 聊天输入框
    # 海象运算符 := 是 Python 3.8+ 的语法，意思是：把用户输入的内容赋给 query，如果用户确实输入了东西（非空），就进入 if 块。如果用户没输入，这行代码后面的代码不会执行。
    if query := st.chat_input("输入你想问的关于这篇 PDF 的问题..."):
        # 1. 显示用户问题
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        # 2. 检索与生成
        with st.chat_message("assistant"):  #它的作用是立刻在用户问题下方生成一个 AI 的气泡，并在里面转圈圈（st.spinner），让用户知道系统正在工作，没有卡死。
            with st.spinner("双路混合检索中..."):
                # ================= 1. 双路检索与 RRF 融合计算 =================
                # 向量检索
                query_vector = model.encode(query)
                vec_scores = np.dot(doc_vectors, query_vector) / (
                        np.linalg.norm(doc_vectors, axis=1) * np.linalg.norm(query_vector)
                )

                # BM25 检索
                tokenized_query = query.lower().split(" ")
                bm25_scores = bm25.get_scores(tokenized_query)

                # RRF 融合
                vec_rank = np.argsort(np.argsort(-vec_scores))
                bm25_rank = np.argsort(np.argsort(-bm25_scores))
                combined_scores = 1.0 / (60 + vec_rank) + 1.0 / (60 + bm25_rank)

                # 取综合得分最高的 2 个片段
                top_indices = np.argsort(-combined_scores)[:2]
                context = "\n\n".join([docs[i] for i in top_indices])

                # ================= 2. 显示原文依据 =================
                with st.expander("🔍 点击查看：本次回答提取的 PDF 原文依据"):    #st.expander 创建了一个可折叠的面板。默认是折叠的，用户点击才会展开
                    st.info(context)    #st.info 在面板里画了一个浅蓝色的框，把原文放进去

                # ================= 3. 构建 Prompt 并调用 API =================
                prompt = f"""
    你是一个专业的学术助手。请严格根据下面提供的【参考资料】，回答用户的【问题】。
    如果参考资料中没有相关信息，请直接回答“根据提供的资料无法回答”。

    【参考资料】：
    {context}

    【问题】：
    {query}
    """

                client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
                messages_payload = [{"role": "system", "content": "你是一个严谨的科研助手。"}]
                messages_payload.extend(st.session_state.messages[-6:])
                messages_payload.append({"role": "user", "content": prompt})

                try:
                    response = client.chat.completions.create(
                        model="deepseek-chat",
                        messages=messages_payload,
                        temperature=0.3,
                    )
                    answer = response.choices[0].message.content

                    # 打印大模型的回答
                    st.markdown(answer)

                    # 显示本次调用的 Token 消耗
                    usage = response.usage
                    st.caption(
                        f"📊 API 消耗统计：输入 {usage.prompt_tokens} tokens | 输出 {usage.completion_tokens} tokens")

                    st.session_state.messages.append({"role": "assistant", "content": answer})
                except Exception as e:
                    st.error(f"调用 API 失败：{e}")

else:
    if uploaded_file is None:
        st.info("👈 请在左侧上传你的 PDF 文件")
    elif not api_key:
        st.info("👈 请在左侧输入你的 DeepSeek API Key")