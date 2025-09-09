from typing import List, Dict
import random

class ContentRetriever:
    def __init__(self, embedding_manager):
        self.embedding_manager = embedding_manager
    
    def get_relevant_content_for_notes(self, chunks: List[str], max_chunks: int = 10) -> str:
        """Get relevant content for notes generation"""
        # For notes, we want comprehensive coverage
        if len(chunks) <= max_chunks:
            return " ".join(chunks)
        
        # Sample chunks to ensure variety
        selected_chunks = random.sample(chunks, max_chunks)
        return " ".join(selected_chunks)
    
    def get_content_for_flashcards(self, chunks: List[str], max_chunks: int = 8) -> str:
        """Get content optimized for flashcard generation"""
        # Focus on key concepts
        if len(chunks) <= max_chunks:
            return " ".join(chunks)
        
        selected_chunks = random.sample(chunks, max_chunks)
        return " ".join(selected_chunks)
    
    def get_content_for_mcq(self, chunks: List[str], max_chunks: int = 8) -> str:
        """Get content for MCQ generation"""
        if len(chunks) <= max_chunks:
            return " ".join(chunks)
        
        selected_chunks = random.sample(chunks, max_chunks)
        return " ".join(selected_chunks)
    
    def search_for_qa(self, question: str, top_k: int = 3) -> str:
        """Search relevant content for Q&A"""
        similar_chunks = self.embedding_manager.search_similar(question, top_k)
        return " ".join(similar_chunks)