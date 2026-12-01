import config
import numpy as np
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from pdf_processor import PDFProcessor

class HybridRetriever:
    def __init__(self,docs):
        self.docs = docs
        print('正在加载Embedding模型····')
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        docs_vectors = self.model.encode(docs)

        print('正在构建BM25关键词索引···')
        tokenized_docs = [doc.lower().split() for doc in docs]
        bm25 = BM25Okapi(tokenized_docs)
        self.doc_vectors = docs_vectors
        self.bm25 = bm25

    def search_vector(self,query):
        query_vectors = self.model.encode(query)
        vec_scores = (np.dot(self.doc_vectors,query_vectors)
                           / (np.linalg.norm(self.doc_vectors,axis = 1) * np.linalg.norm(query_vectors)))
        return vec_scores

    def search_bm25(self,query):
        tokenized_query = query.lower().split(' ')
        bm25_scores = self.bm25.get_scores(tokenized_query)
        return bm25_scores

    # def search(self,query,top_k = 5):
    #     vec_scores = self.search_vector(query)
    #     bm25_scores = self.search_bm25(query)
    #     vec_rank = np.argsort(np.argsort(-vec_scores))
    #     bm25_rank = np.argsort(np.argsort(-bm25_scores))
    #     combined_scores = 1.0 / (60 + vec_rank) + 1.0 / (60 + bm25_rank)
    #     top_indices = np.argsort(-combined_scores)[:top_k]
    #     context = "\n\n".join([self.docs[i] for i in top_indices])
    #     return context,top_indices

    def search(self, query, top_k=5):
        vec_scores = self.search_vector(query)
        bm25_scores = self.search_bm25(query)
        vec_rank = np.argsort(np.argsort(-vec_scores))
        bm25_rank = np.argsort(np.argsort(-bm25_scores))
        combined_scores = 1.0 / (60 + vec_rank) + 1.0 / (60 + bm25_rank)
        order = np.argsort(-combined_scores)

        print("\n=== 检索排名前5 ===")
        for rank, idx in enumerate(order[:5]):
            print(f"[rank {rank}] chunk {idx}  score={combined_scores[idx]:.4f}")
            print("   ", self.docs[idx][:80].replace('\n', ' '))
            print()

        top_indices = order[:top_k]
        context = "\n\n".join([self.docs[i] for i in top_indices])
        return context, top_indices


if __name__ == '__main__':
    processor = PDFProcessor("Attention Is All You Need.pdf")
    docs = processor.process()
    hb = HybridRetriever(docs)
    query = input("输入你的问题：\n")
    context,top_indices = hb.search(query)
    print(context.replace('\n','')[:500])



