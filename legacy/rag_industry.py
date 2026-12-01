'''
import os:
    python标准库os，用来访问操作系统相关的功能（如环境变量、文件路径等）
    必须放在最前面，因为后来要用它来设置环境变量
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    作用：把Hugging Face的默认下载地址从官方站点切换到国内镜像站hf-mirror.com
    背景：Hugging Face是AI大模型的最大托管平台（hugging face。co）
         国内不能直接访问
         hf-mirror.com是国内社区搭建的镜像站
    HF_ENDPOINT：是 Hugging Face 官方提供的一个环境变量，
                 用来告诉其 Python 库（如 huggingface_hub、transformers）
                 应该连接哪个服务器地址来下载模型和数据集
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    作用：关闭 Hugging Face 关于符号链接（symlink）的警告信息。
    背景
        huggingface_hub 下载模型时，会先把文件存到缓存目录 ~/.cache/huggingface/，再用符号链接的方式把文件"挂"到项目目录里，这样多个项目可以共用同一份模型文件、节省磁盘空间。
        但在 Windows 系统上，普通用户创建符号链接需要管理员权限，或者文件系统不支持（如某些 FAT 格式磁盘）。这时候库会打印一条长长的 warning 提示：
        UserWarning: cache system relies on symlinks ...
        这条警告不影响程序运行，但很吵、让人误以为出错了。把该环境变量设为 "1" 就能抑制这条警告，让输出更干净。
'''

import os
# 务必保证这两行在最前面！在所有 import 之前！
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import re   # Python 的正则表达式模块
'''
    re 是 Python 标准库之一，用来做文本模式匹配和查找替换，比如：
    检查字符串是否符合某种格式（邮箱、手机号）
    从文本里提取特定内容
    按复杂规则替换字符串
'''
import pymupdf  #PyMuPDF 库——一个用于解析、提取、渲染 PDF（及其他文档）的 Python 第三方库
'''
    PyMuPDF 是对底层 MuPDF（C 语言写的高性能 PDF/文档渲染引擎）的 Python 封装。
    它的导入名就是 pymupdf（老版本也叫 fitz）。
    主要能力：读 PDF 文字/图片/表格、按页操作、把 PDF 页面渲染成图片、提取目录、合并/拆分 PDF、加注释等。
'''
import numpy as np
'''
    numpy 在这里是"把一堆片段向量一次性算出相似度、排好名、挑出最相关的几条"的运算引擎。
    如果没有 numpy，这段 RAG 检索要么写得很啰嗦，要么慢到没法用。
'''
from sentence_transformers import SentenceTransformer
'''
    这行是从 sentence-transformers 库中导入 SentenceTransformer 这个类，
    用来把文本编码成向量（embedding）——也就是把一句话/一段话变成一串数字，让计算机能算"语义相似度"。
    它是：
        （1）sentence-transformers 是一个专门做句子/文本向量化的第三方库，底层基于 Hugging Face 的 transformers + PyTorch
        （2）SentenceTransformer 是它的核心类，加载一个预训练模型后，调用 .encode() 就能把文本变成向量
        （3）典型能力：语义搜索、文本聚类、去重、相似度计算、RAG 检索
    关于 'all-MiniLM-L6-v2' 这个模型:
        是 sentence-transformers 官方提供的轻量级英文模型，约 80MB，384 维向量。
        速度快、效果好，常被用作入门/基线模型。
        你代码里注释也写了"可以换成 zh 版本"——如果处理中文，建议换 paraphrase-multilingual-MiniLM-L12-v2 或 BAAI/bge-small-zh-v1.5 这类中文/多语模型，效果会好很多。
'''
from openai import OpenAI
'''
    from openai import OpenAI 是从 openai 这个 Python 库里导入 OpenAI 这个类。
    它的作用是：创建一个能调用"兼容 OpenAI 接口"的大模型服务的客户端。
    它是：
        （1）库：openai 是 OpenAI 官方出的 Python SDK，用来调用 GPT 系列模型
        （2）类：OpenAI 是客户端类，实例化后通过 client.chat.completions.create(...) 发请求
        （3）关键点：它不只用于 OpenAI，任何"兼容 OpenAI API 格式"的服务都能用它调用（DeepSeek、通义、Moonshot、本地 vLLM 等）
'''
from rank_bm25 import BM25Okapi
'''
    from rank_bm25 import BM25Okapi 是从 rank_bm25 这个第三方库里导入 BM25Okapi 这个类。
    作用是：做基于关键词的传统检索（BM25 算法），也就是你 RAG 系统里"双路检索"中的关键词检索那一路。
    BM25:
        BM25 是一个经典的信息检索（IR）算法，用于衡量"一个查询词和一篇文档有多相关"。
        它是搜索引擎（如 Elasticsearch、Lucene）的默认打分算法。
        BM25核心思想：
            （1）词频（TF）：查询词在文档里出现越多，越相关（但有饱和，不会无限加分）
            （2）逆文档频率（IDF）：越罕见的词越重要。比如"transformer"比"the"更有区分度
            （3）文档长度归一化：长文档天然词多，要打折，避免长文档占便宜
            用一句话概况：BM25 = 看查询词在文档里出现得多不多、这个词稀不稀有、文档长不长，综合打分。
    BM250Kapi:
        rank_bm25 是一个纯 Python 实现的轻量 BM25 库，BM25Okapi 是它提供的类，实现了 Okapi BM25 这个经典变体。
        它在RAG里的作用：
            （1）路线A：SentenceTransformer + 余弦相似度--> 理解语义，比如"作者是谁"能匹配到"by Ashish Vaswani"
            （2）路线B:BM25Okapi --> 精准匹配字面词，比如查"Vaswani"、"BLEU 28.4"这种专有名词/数字
        
'''

# ================= 1. 工业级 PDF 解析 =================
#RAG 系统的第一步：把 PDF 里的全部文字读出来，拼成一个大字符串
pdf_filename = "your_pdf_file.pdf"
print(f"正在使用 PyMuPDF 读取：{pdf_filename} ...")

all_text = ""   #用来累积所以页的文字
doc = pymupdf.open(pdf_filename)
for page in doc:
    #1.提取正文
    all_text += page.get_text("text") + "\n"
    #2.单独提取表格，转成markdown保留结构，markdown能保留行列结构，大模型理解起来比散乱的纯文本准确的多
    tables = page.find_tables()
    for table in tables:
        all_text += '\n[表格内容]\n'
        all_text += table.to_markdown() + '\n'
print(f"读取成功，总字符数：{len(all_text)}")


# ================= 2. 基于段落的滑窗切分 =================
#这一部分是把整篇PDF的完整文本切成一个个固定长度的小片段，供后面的向量化和检索使用
'''
为什么需要切分？
    大模型和向量模型都有输入长度上限，而且检索时我们希望返回的是“最相关的一小段”，而不是整篇论文
    所以要把长文本切成几百字的小块，每块作为一个独立检索单元--->这就是chunking(切分)
'''
def split_text(text, chunk_size=500, overlap=50):
    '''

    :param text: 待切分的完整文本，即all_text
    :param chunk_size: 每个片段的目标最大长度，500个字符
    :param overlap: 相邻片段之间重叠50个字符
    :return:
    '''
    # 先按换行符切分，尽量保留段落完整性
    paragraphs = text.split('\n')
    chunks = [] #存最终所有片段
    current_chunk = ""  #存正在拼装中的那个片段

    for p in paragraphs:
        #情况1：当前片段还能装下这个段落：已有内容 + 这个段落 <= 500
        if len(current_chunk) + len(p) <= chunk_size:
            current_chunk += p + " "
        else:
            #情况2：装不下了，该收尾了
            '''
                if current_chunk:
                    chunks.append(current_chunk.strip())
                以上是“非空才保存”，如果 current_chunk 是空串，保存进去就会在 chunks 里产生一个空片段，
                后面向量化、检索都会出问题（空文本没意义）。所以先检查再存。
            '''
            if current_chunk: chunks.append(current_chunk.strip())
            current_chunk = current_chunk[-overlap:] + p + " "
    if current_chunk: chunks.append(current_chunk.strip())  #循环跑完后，最后一个 current_chunk 还留在手里没保存
    return chunks


docs = split_text(all_text)
print(f"已切分为 {len(docs)} 个资料片段。")

# ================= 3. 双路检索引擎初始化 =================
#这一部分是系统启动时的“建索引”阶段 --> 在用户提问前，先把所有的文档片段预先处理好，存在两种可快速的索引
print("正在加载 Embedding 模型...")
# 这里换成目前榜单极强的小模型（你可以换成 zh 版本）
model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2') #加载模型
#。encode()会批量把每一个片段转成384维向量
#doc_vectors是一个numpy二维数组，形状（片段数，384)
'''
关键点：这一步是一次性把所有片段都编码好存起来，而不是等用户提问时才编码。
       因为编码是要跑神经网络的，比较慢。
       提前算好，提问时只需编码用户那一句话，速度快得多---->这就是建索引的意义
'''
doc_vectors = model.encode(docs)    #把所有片段编码成向量，默认会并行、分批处理，比for循环快得多

print("正在构建 BM25 关键词索引...")
# 初始化 BM25（用于精准匹配标题、作者这种字面词）
#关键在 .split(" ") 的返回值——它切出来的是一个列表，不是字符串
tokenized_docs = [doc.lower().split(" ") for doc in docs]   #把每个片段转小写、按空格切成词列表
'''
把分词后的所有文档喂给BM250kapi，它会预先统计：
    （1）每个词在每篇文档里出现几次（词频）
    （2）每个词在多少篇文档里出现过（算IDF，越稀有越重要）
    （3）每篇文档的长度
    这些统计量就是 BM25 的"索引"，存好后，用户提问时 bm25.get_scores(query) 就能瞬间算出每个片段的得分，不用每次重新扫全文。
'''
bm25 = BM25Okapi(tokenized_docs)

# ================= 4. 初始化大模型客户端 =================
client = OpenAI(api_key="你的_DeepSeek_API_Key_填在这里", base_url="https://api.deepseek.com")
'''
client:变量名，存这个客户端对象，后面用 client.chat.completions.create(...)
OpenAI：实例化 OpenAI 客户端类（从 openai 库导入的）
api_key：你的密钥，用来鉴权 + 计费。DeepSeek 后台生成的那个 sk-...
base_url：请求发往哪个服务器。默认是 OpenAI 官方，这里改成 DeepSeek 的地址
关键点：为什么用 OpenAI 类调 DeepSeek？
    OpenAI 这个名字容易让人以为只能调 OpenAI 的模型，其实：
    它就是一个"按 OpenAI API 格式发 HTTP 请求"的客户端。
    DeepSeek 的接口完全兼容 OpenAI 格式，所以只要把 base_url 换成 https://api.deepseek.com，api_key 换成 DeepSeek 的 key，就能用同一套代码调 DeepSeek。
    这就是"OpenAI 兼容接口"的好处：一套代码，换 base_url 就能换厂商（DeepSeek、通义、Moonshot、本地 vLLM 都行）。  
'''
# ================= 5. 多轮对话 + 混合检索 =================
print("\n" + "=" * 50)
print("🏭 工业级 RAG 系统启动！(混合检索 + 多轮记忆)")
print("=" * 50 + "\n")

#对话记忆容器：一个空列表，用来存多轮对话历史。后面每问一次、答一次
chat_history = []

while True:
    query = input("🙋 你的问题：")    #从终端读用户输入，存到query
    if query.strip().lower() in ['quit', 'exit', 'q']:
        break
    if not query.strip(): continue  #如果输入全是空白（回车空提交），continue跳过本轮，不处理

    print("🔍 正在执行双路混合检索...")

    # --- 路线A：向量语义检索 ---
    query_vector = model.encode(query)
    # 计算余弦相似度
    '''
    np.dot(doc_vectors, query_vector) :一次性算query和所有片段的点积，得到一个长度 = 片段数的数组
     np.linalg.norm(..., axis=1)：每行（每个片段向量）的模长
     这个整体是 余弦相似度公式：A·B / (|A|·|B|)
     得到 query 与每个片段的语义相似度，vec_scores 是长度 = 片段数的数组。
    '''
    vec_scores = np.dot(doc_vectors, query_vector) / (
            np.linalg.norm(doc_vectors, axis=1) * np.linalg.norm(query_vector)
    )

    # --- 路线B：BM25 关键词检索 ---
    tokenized_query = query.lower().split(" ")
    #bm25.get_scores(...) 返回 query 对每个片段的 BM25 得分，bm25_scores 也是长度 = 片段数的数组。
    bm25_scores = bm25.get_scores(tokenized_query)

    # --- 结果融合（RRF 倒数排名融合算法，业界标准） ---
    # 将两路的得分转为排名，再进行综合，避免得分数值范围不同带来的干扰
    '''
    为什么要排名？
         因为两种得分量纲不同：余弦相似度 0~1，BM25 可能 0~几十。
         直接相加会让 BM25 主导。转成排名后，两者都在 0~N-1 的同一尺度上。
    双重argsort 在干什么？ 
         得到"每个元素的排名"，例如：
         scores = [0.9, 0.3, 0.7]
         np.argsort(-scores)              # 排序后的索引 → [0, 2, 1]（0.9最大，排第一）
         np.argsort(np.argsort(-scores))  # 每个元素的排名 → [0, 2, 1]
         # 含义：0.9 排第0名，0.3 排第2名，0.7 排第1名
    核心问题：怎么把"每个片段的得分"转换成"每个片段的排名"？
        （1）np.argsort 的作用：
                np.argsort(x) 不返回排好序的值，而是返回"排序后的下标"。
                代码示例：
                    （1）scores = [0.9, 0.3, 0.7]
                        np.argsort(scores)   # → [1, 2, 0]
                        意思是：从小到大排
                    （2）scores = [0.9, 0.3, 0.7]
                        -scores = [-0.9, -0.3, -0.7]
                        np.argsort(-scores)   # → [0, 2, 1]
                        意思是：加'-'是因为从大到小排（高分在前，因为我们想要高分排名靠前）
    一句话记住：
        np.argsort(np.argsort(-x)) = 把"每个元素的值"转换成"每个元素的名次"（0 最好）。
        第一层 -x + argsort 得到"从高到低的顺序"，第二层 argsort 把顺序翻译回"每个元素自己是第几名"。                 
                    
    '''
    vec_rank = np.argsort(np.argsort(-vec_scores))
    bm25_rank = np.argsort(np.argsort(-bm25_scores))

    #RRF（倒数排名融合）
    # 综合得分（排在前面的得分高）
    # 权重可以调：1 代表向量语义，1 代表关键词
    '''
    RRF（倒数排名融合）
        排名越靠前（数字越小），1/(60+rank) 越大，贡献越多。
        60 是业界经验常数，用来平滑——避免第 1 名和第 2 名差距过大，也让排名靠后的文档仍保留一点分数。
        两路得分相加，综合排名高的片段胜出。
    为什么用 RRF 而不是直接加权求和得分？ 
        因为 RRF 只看排名、不看原始分数量纲，天然免疫"两种分数范围不同"的问题，
        非常稳健，是工业界混合检索的标准做法。
    combined_scores：
        返回的是一个一维 numpy 数组，长度等于文档片段数（len(docs)），每个元素是该片段的"融合综合得分"。
        这个得分不是原始相似度，而是由两路排名换算出来的分数——数值越大越好。
        关键点：
            这里确实没有 for 循环，两个数组是直接"整体对整体"做运算的。
            这就是 numpy 的核心特性：向量化运算（vectorization）。
    '''
    combined_scores = 1.0 / (60 + vec_rank) + 1.0 / (60 + bm25_rank)

    # 取出综合排名最高的前 2 个片段（Top-2）
    '''
    top_indices = np.argsort(-combined_scores)[:2]:
    这一行是从融合得分里挑出最相关的 2 个片段，返回的是这 2 个片段的索引（不是得分、不是文本）
    （1）combined_scores：长度 N 的数组，第 i 个是片段 i 的综合得分（越大越相关）
    （2）-combined_scores：取负号，把"越大越好"变成"越小越好"，方便 argsort 升序排
    （3）np.argsort(...)：返回从小到大排序后的索引。因为取负了，实际就是综合得分从高到低的片段索引
    （4）[:2]：取前 2 个，即综合得分最高的 2 个片段的索引
    疑问：
        （1）argsort 怎么"知道"返回哪些索引？
            ·关键：数组的"索引"和"值"是一一绑定的
            combined_scores 虽然看起来只是一串数字，但 numpy 内部每个数字都记着自己是从第几个位置来的。
                combined_scores = [0.030, 0.010, 0.033, 0.032]
                                    ↑0     ↑1     ↑2     ↑3      ← 这些是"位置/索引"
            np.argsort 做的是：比较这些值，然后返回"值的原始位置"，而不是返回值本身。
                np.argsort(-combined_scores)
                    取负: [-0.030, -0.010, -0.033, -0.032]
                    从小到大排: -0.033 < -0.032 < -0.030 < -0.010
                    它们原来在哪个位置？
                      -0.033 原来在位置 2  → 返回 2
                      -0.032 原来在位置 3  → 返回 3
                      -0.030 原来在位置 0  → 返回 0
                      -0.010 原来在位置 1  → 返回 1
                    → [2, 3, 0, 1]
        （2）拿到索引后，怎么对应回原文？
            ·关键：靠的是同一个索引在 docs 里也指向同一个片段
             回忆整个链路，docs 是原始片段列表：
                docs = ["片段0的原文", "片段1的原文", "片段2的原文", "片段3的原文"]
                             ↑0           ↑1           ↑2           ↑3
             而 combined_scores[i] 是片段 i 的得分。这个"i"从哪来？就是当初 docs 的下标。因为建索引时：
                 doc_vectors = model.encode(docs)        # doc_vectors 第 i 行 = docs[i] 的向量
                 bm25_scores = bm25.get_scores(...)      # bm25_scores 第 i 个 = docs[i] 的得分
             ·所有数组的第 i 个元素，都对应 docs[i]。这就是"下标对齐"
    '''
    top_indices = np.argsort(-combined_scores)[:2]

    # 将两个片段拼起来，作为上下文喂给大模型
    '''
    step 1:[docs[i] for i in top_indices] —— 取出原文
            这是列表推导式，等价于：
                texts = []
                for i in top_indices:      # 比如 i = 2, 然后 i = 3
                    texts.append(docs[i])  # 取 docs[2]、docs[3]
    step 2:"\n\n".join(...) —— 拼接成字符串
            join 的用法是：分隔符.join(字符串列表)，把列表里的字符串用分隔符连起来。
                "\n\n".join(["片段2原文", "片段3原文"])
                 → "片段2原文\n\n片段3原文"
            结果： 
                片段2原文

                片段3原文
            "\n\n":空一行，段落分明： 大模型能清楚识别"这是两段独立的参考资料"
    '''
    context = "\n\n".join([docs[i] for i in top_indices])

    # 调试：看看工业级检索捞出了什么
    print(f"\n【🕵️‍♂️ 混合检索捞出的原文预览】\n{context[:200]}...\n")

# ================= 6. 大模型生成 =================
    prompt = f"""
你是一个专业的学术助手。请严格根据下面提供的【参考资料】，回答用户的【问题】。
如果参考资料中没有相关信息，请直接回答“根据提供的资料无法回答”。

【参考资料】：
{context}

【问题】：
{query}
"""
    '''
    以上是RAG 的"提示词模板"（prompt）——把检索到的资料 context 和用户问题 query 拼成一段结构化文字，发给大模型，指挥它怎么回答。
    这是整个系统"决定回答质量"的关键一环。
    '''
    messages_payload = [{"role": "system", "content": "你是一个严谨的科研助手。"}]
    messages_payload.extend(chat_history)
    #这个prompt会被当成user消息放进对话
    messages_payload.append({"role": "user", "content": prompt})

    #以下是:真正调用大模型、拿到回答、并存入多轮记忆的收尾环节，外面用 try/except 包住防止网络/API 出错导致程序崩溃。逐块拆。
    '''
    调用远程 API 是最容易出错的一步：网络断、key 失效、余额不足、服务器超时、限流……任何一样都会抛异常。
        没有 try：一旦出错，整个程序直接崩溃退出，前面建的索引全白费。
        有 try：捕获异常，打印错误信息，程序继续跑，用户可以重新提问。
    '''
    try:
        '''
        client.chat.completions.create(...) —— 真正发请求
            这是整段代码里唯一真正联网的一行。前面 OpenAI(...) 只是建客户端，这里才拿着 key 去 DeepSeek 服务器请求。
        返回值response:
            返回的是一个结构化对象（ChatCompletion），不是你想要的文字。里面包含很多字段:
                    response.id              # 请求 ID
                    response.model           # 实际用的模型
                    response.choices         # 候选回答列表（通常1个）
                    response.usage           # token 用量统计
        *重点讲 temperature:
            值	          效果	                      适合
            0	   几乎确定性，每次选最可能的词	      事实问答、代码
            0.3  	   偏保守、稳定	              RAG 学术问答（你这里） ✅
            0.7 	      平衡	                     通用对话
            1.0+	    发散、有创意	               写作、头脑风暴 
        '''
        response = client.chat.completions.create(
            model="deepseek-chat",  #对应 DeepSeek-V3 系列
            messages=messages_payload,
            temperature=0.3,    #随机性/创造性参数，范围 0~2
        )
        '''
        answer = response.choices[0].message.content —— 从对象里抠出文字
                这是最容易让新手困惑的一行。逐层剥：
                response
                 └── .choices          # 候选回答列表，通常只有 1 个，所以 [0]
                      └── [0]
                           └── .message        # 这条候选的"消息对象"
                                └── .content   # 消息的正文文字 ← 真正要的内容
        '''
        answer = response.choices[0].message.content
        print("\n🤖 大模型回答：")
        print(answer)
        print("-" * 50 + "\n")

        # 存入记忆
        chat_history.append({"role": "user", "content": query})
        chat_history.append({"role": "assistant", "content": answer})

    except Exception as e:
        print(f"\n❌ 调用 API 失败：{e}")
