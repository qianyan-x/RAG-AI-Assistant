import re

import pymupdf
import config

class PDFProcessor:
    def __init__(self,pdf_path):
        self.pdf_path = pdf_path
        pass

    def extract_text(self):
        print("正在使用PyMuPDF读取···")
        all_text = ""
        doc = pymupdf.open(self.pdf_path)
        for page in doc:
            #提取正文
            all_text += page.get_text('text') + '\n'
            #提取表格
            tables = page.find_tables()
            for table in tables:
                all_text += '\n表格内容\n'
                all_text += table.to_markdown() + '\n'
        # ================= 🚨 新增：正则清洗！！！ =================
        # 1. 把 <EOS>、<pad> 这种乱码标记直接删掉
        all_text = re.sub(r'<[^>]+>', '', all_text)
        # 2. 把连续的换行和空格压缩成一个空格（让文本变连贯）
        all_text = re.sub(r'\s+', ' ', all_text)
        # ====================================================
        return all_text

    def split_text(self,all_text,chunk_size = 500,overlap = 50):
        paragraphs = all_text.split('\n')
        chunks = []
        current_chunk = ""
        for p in paragraphs:
            if len(current_chunk) + len(p) <= chunk_size:
                current_chunk += p + ' '
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = current_chunk[-overlap:] + p +' '
        if current_chunk:
            chunks.append(current_chunk.strip())
        return chunks

    def process(self):
        all_text = self.extract_text()
        chunks = self.split_text(all_text,500,50)
        return chunks

# if __name__ == '__main__':
#     #1.实例化
#     processor = PDFProcessor("Attention Is All You Need.pdf")
#     #2.调用processor方法
#     docs = processor.process()
#     #3.打印结果
#     print(f'一共切分了{len(docs)}块')
#     print(f'第一块预览：{docs[0][:100]}')
