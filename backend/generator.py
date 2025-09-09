from transformers import pipeline
import torch
import random
from typing import Dict, List
from collections import defaultdict
from utils.prompts import *

class ContentGenerator:
    def __init__(self):
        """Initialize the summarization model (BART)"""
        try:
            model_name = "facebook/bart-large-cnn"
            device = 0 if torch.cuda.is_available() else -1

            self.generator = pipeline(
                "summarization",
                model=model_name,
                device=device
            )
        except Exception as e:
            print(f"Error initializing summarizer: {e}")
            self.generator = None

    def generate_notes(self, content: str) -> str:
        """Generate structured notes with short headings + multiple bullet points"""
        try:
            if not self.generator:
                return self._create_fallback_notes(content)

            chunk_size = 1024
            chunks = [content[i:i+chunk_size] for i in range(0, len(content), chunk_size)]

            topic_dict = defaultdict(list)

            for chunk in chunks:
                input_len = len(chunk.split())
                if input_len < 50:
                    continue

                max_len = min(250, max(60, int(input_len * 0.6)))
                min_len = min(80, max(30, int(input_len * 0.3)))

                summary = self.generator(
                    chunk,
                    max_length=max_len,
                    min_length=min_len,
                    do_sample=False,
                    truncation=True
                )[0]['summary_text']

                sentences = [s.strip() for s in summary.split(". ") if len(s.strip()) > 5]
                if not sentences:
                    continue

                # Short heading: first 4–6 words only
                heading_words = sentences[0].split()
                heading = " ".join(heading_words[:6])
                heading = heading.capitalize()

                # Remaining + break long ones into sub-points
                for s in sentences[1:]:
                    subs = s.replace(";", ".").split(".")
                    for sub in subs:
                        if len(sub.strip()) > 5:
                            topic_dict[heading].append(sub.strip().rstrip("."))

            # Format into notes
            notes = "# Study Notes\n\n"
            for topic, points in topic_dict.items():
                notes += f"### {topic}\n"
                for p in points:
                    notes += f"- {p}.\n"
                notes += "\n"

            return notes

        except Exception as e:
            print(f"Error in notes generation: {e}")
            return self._create_fallback_notes(content)

    def _create_fallback_notes(self, content: str) -> str:
        """Fallback: simple keyword-based bullet points"""
        sentences = content.split('. ')
        notes = "# Study Notes\n\n"
        for s in sentences[:100]:
            if len(s.strip()) > 40:
                notes += f"- {s.strip().rstrip('.')}.\n"
        return notes

    def generate_flashcards(self, content: str) -> List[Dict]:
        """Generate flashcards (rule-based fallback)"""
        try:
            return self._create_fallback_flashcards(content)
        except Exception as e:
            print(f"Error generating flashcards: {e}")
            return self._create_fallback_flashcards(content)

    def _create_fallback_flashcards(self, content: str) -> List[Dict]:
        sentences = [s.strip() for s in content.split('.') if len(s.strip()) > 30]
        flashcards = []
        difficulties = ['Easy'] * 7 + ['Medium'] * 8 + ['Hard'] * 5

        for i, sentence in enumerate(sentences[:20]):
            words = sentence.split()
            if len(words) > 5:
                key_term = ' '.join(words[:3])
                flashcard = {
                    "question": f"What is {key_term}?",
                    "answer": sentence,
                    "difficulty": difficulties[i] if i < len(difficulties) else "Medium"
                }
                flashcards.append(flashcard)

        while len(flashcards) < 20:
            flashcards.append({
                "question": "Study the content carefully",
                "answer": "Review all materials thoroughly",
                "difficulty": "Easy"
            })

        return flashcards[:20]

    def generate_mcqs(self, content: str) -> List[Dict]:
        """Generate multiple choice questions (rule-based fallback)"""
        try:
            return self._create_fallback_mcqs(content)
        except Exception as e:
            print(f"Error generating MCQs: {e}")
            return self._create_fallback_mcqs(content)

    def _create_fallback_mcqs(self, content: str) -> List[Dict]:
        sentences = [s.strip() for s in content.split('.') if len(s.strip()) > 20]
        mcqs = []
        difficulties = ['Easy'] * 7 + ['Medium'] * 8 + ['Hard'] * 5

        for i, sentence in enumerate(sentences[:20]):
            words = sentence.split()
            if len(words) > 8:
                key_word = words[len(words)//2]
                question_text = sentence.replace(key_word, "____")

                other_words = [w for w in words if w != key_word and len(w) > 3][:3]
                while len(other_words) < 3:
                    other_words.append(f"Option{len(other_words)+1}")

                options = [key_word] + other_words[:3]
                random.shuffle(options)

                correct_index = options.index(key_word)
                correct_letter = ['A', 'B', 'C', 'D'][correct_index]

                mcq = {
                    "question": f"Fill in the blank: {question_text}",
                    "options": {
                        "A": options[0],
                        "B": options[1],
                        "C": options[2],
                        "D": options[3]
                    },
                    "correct_answer": correct_letter,
                    "explanation": f"The correct answer is '{key_word}' as mentioned in the context: {sentence}",
                    "difficulty": difficulties[i] if i < len(difficulties) else "Medium"
                }
                mcqs.append(mcq)

        while len(mcqs) < 20:
            mcqs.append({
                "question": "What should you do to study effectively?",
                "options": {
                    "A": "Read carefully",
                    "B": "Skip content", 
                    "C": "Ignore details",
                    "D": "Avoid practice"
                },
                "correct_answer": "A",
                "explanation": "Reading carefully is essential for effective studying",
                "difficulty": "Easy"
            })

        return mcqs[:20]

    def generate_qa_response(self, question: str, context: str) -> str:
        """Generate response for Q&A (rule-based search)"""
        try:
            if not context.strip():
                return "I don't have enough context from the PDF to answer this question. Please make sure you've uploaded a PDF file."

            sentences = context.split('.')
            relevant_sentences = [s for s in sentences if any(word.lower() in s.lower() for word in question.split())]

            if relevant_sentences:
                response = '. '.join(relevant_sentences[:3]) + '.'
                return response
            else:
                return f"Based on the uploaded content, I couldn't find specific information about '{question}'. The content mainly discusses the topics covered in your PDF."
        except Exception as e:
            return f"I encountered an error while processing your question: {str(e)}"
