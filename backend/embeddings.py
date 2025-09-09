from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from typing import List
import pickle
import os

class EmbeddingManager:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """Initialize with a lightweight sentence transformer model"""
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.chunks = []
        
    def create_embeddings(self, text_chunks: List[str]) -> np.ndarray:
        """Create embeddings for text chunks"""
        try:
            embeddings = self.model.encode(text_chunks, convert_to_tensor=False)
            return np.array(embeddings).astype('float32')
        except Exception as e:
            raise Exception(f"Error creating embeddings: {str(e)}")
    
    def build_faiss_index(self, text_chunks: List[str]):
        """Build FAISS index for similarity search"""
        try:
            self.chunks = text_chunks
            embeddings = self.create_embeddings(text_chunks)
            
            # Create FAISS index
            dimension = embeddings.shape[1]
            self.index = faiss.IndexFlatL2(dimension)
            self.index.add(embeddings)
            
        except Exception as e:
            raise Exception(f"Error building FAISS index: {str(e)}")
    
    def search_similar(self, query: str, top_k: int = 5) -> List[str]:
        """Search for similar chunks to the query"""
        if self.index is None or not self.chunks:
            return []
        
        try:
            query_embedding = self.model.encode([query], convert_to_tensor=False)
            query_embedding = np.array(query_embedding).astype('float32').reshape(1, -1)  # 🔧 reshape
            
            _, indices = self.index.search(query_embedding, top_k)
            
            similar_chunks = [self.chunks[i] for i in indices[0] if i < len(self.chunks)]
            return similar_chunks
        except Exception as e:
            return []
