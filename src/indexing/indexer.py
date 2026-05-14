import os
from typing import Optional

import chromadb
from chromadb.config import Settings as ChromaSettings


class DocumentIndexer:
    """文档索引器：切片、向量嵌入、ChromaDB存储与检索"""

    def __init__(
        self,
        embedding_model_name: str = "all-MiniLM-L6-v2",
        persist_dir: str = "data/chroma_db",
        chunk_size: int = 256,
        chunk_overlap: int = 20,
    ):
        self.embedding_model_name = embedding_model_name
        self.persist_dir = persist_dir
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self._embedding_model = None
        self._chroma_client: Optional[chromadb.PersistentClient] = None
        self._collection: Optional[chromadb.Collection] = None

    @property
    def embedding_model(self):
        if self._embedding_model is None:
            from sentence_transformers import SentenceTransformer
            print(f"正在加载嵌入模型: {self.embedding_model_name}")
            self._embedding_model = SentenceTransformer(self.embedding_model_name)
        return self._embedding_model

    @property
    def chroma_client(self) -> chromadb.PersistentClient:
        if self._chroma_client is None:
            os.makedirs(self.persist_dir, exist_ok=True)
            self._chroma_client = chromadb.PersistentClient(
                path=self.persist_dir,
                settings=ChromaSettings(anonymized_telemetry=False),
            )
        return self._chroma_client

    @property
    def collection(self) -> chromadb.Collection:
        if self._collection is None:
            self._collection = self.chroma_client.get_or_create_collection(
                name="movie_documents",
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    def build_index(self, documents: list[dict], force_rebuild: bool = False) -> None:
        """构建向量索引"""
        existing_count = self.collection.count()
        if existing_count > 0 and not force_rebuild:
            print(f"索引已存在 ({existing_count} 条记录)，跳过构建。使用 force_rebuild=True 强制重建。")
            return

        if force_rebuild and existing_count > 0:
            print("正在清除旧索引...")
            self.chroma_client.delete_collection("movie_documents")
            self._collection = None

        texts = [doc["text"] for doc in documents]
        metadatas = [
            {"movie_id": doc["movie_id"], "title": doc["title"], "genres": doc["genres"]}
            for doc in documents
        ]
        ids = [f"movie_{doc['movie_id']}" for doc in documents]

        from langchain_text_splitters import RecursiveCharacterTextSplitter
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n", "。", "，", " ", ""],
        )

        all_chunks = []
        all_metadata = []
        all_ids = []

        for i, (text, meta, doc_id) in enumerate(zip(texts, metadatas, ids)):
            chunks = text_splitter.split_text(text)
            if len(chunks) == 0:
                continue
            for j, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                all_metadata.append(meta)
                all_ids.append(f"{doc_id}_chunk_{j}")

        print(f"正在向量化 {len(all_chunks)} 个文本块...")
        embeddings = self.embedding_model.encode(all_chunks, show_progress_bar=True).tolist()

        print(f"正在存入 ChromaDB...")
        batch_size = 500
        for start in range(0, len(all_chunks), batch_size):
            end = min(start + batch_size, len(all_chunks))
            self.collection.add(
                embeddings=embeddings[start:end],
                documents=all_chunks[start:end],
                metadatas=all_metadata[start:end],
                ids=all_ids[start:end],
            )

        print(f"索引构建完成，共 {self.collection.count()} 条记录。")

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        """向量相似度检索"""
        query_embedding = self.embedding_model.encode([query]).tolist()
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        output = []
        if results["ids"] and results["ids"][0]:
            for i in range(len(results["ids"][0])):
                output.append({
                    "id": results["ids"][0][i],
                    "document": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "score": 1.0 - results["distances"][0][i],  # cosine distance -> similarity
                })
        return output

    def search_by_embedding(self, embedding: list[float], top_k: int = 10) -> list[dict]:
        """使用预计算的嵌入向量检索"""
        results = self.collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        output = []
        if results["ids"] and results["ids"][0]:
            for i in range(len(results["ids"][0])):
                output.append({
                    "id": results["ids"][0][i],
                    "document": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "score": 1.0 - results["distances"][0][i],
                })
        return output