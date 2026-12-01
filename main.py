if __name__ == '__main__':
    #1.导入需要的类
    from core.pdf_processor import PDFProcessor
    from core.retriever import HybridRetriever
    from core.llm_client import DeepSeekClient
    from core import config

    #2.实例化处理模块
    processor = PDFProcessor("Attention Is All You Need.pdf")
    docs = processor.process()

    #3.实例化检索模块
    retriever = HybridRetriever(docs)

    #4.实例化大模型模块
    llm = DeepSeekClient(api_key = "your_deepseek_api_key")

    while True:
        query = input("\n🙋 你的问题：")
        if query.lower() in ['quit','exit']:
            break

        #5.检索
        context,top_indices = retriever.search(query,5)
        print(f"\n【🕵️‍♂️ 检索成功，命中片段：{top_indices}】")

        #6.生成
        print("🤖 正在思考...")
        answer = llm.generate_answer(query, context)

        print(f"\n💡 大模型回答：\n{answer}")
