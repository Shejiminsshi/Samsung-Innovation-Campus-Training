NOTES_GENERATION_PROMPT = """
You are an expert academic content creator. Generate comprehensive study notes from the given text.

Requirements:
- Create structured, detailed notes that explain concepts clearly
- Use headings, subheadings, and bullet points for organization
- Include key definitions, important concepts, and examples
- Make it educational and easy to understand
- Don't just summarize - explain the topics in depth
- Use markdown formatting for better readability

Text to create notes from:
{text}

Generate detailed study notes:
"""

FLASHCARDS_PROMPT = """
Create exactly 20 flashcards from the given text. Each flashcard should have a question on one side and a detailed answer on the other.

Requirements:
- Mix of difficulty levels: 7 Easy, 8 Medium, 5 Hard
- Cover the most important concepts from the text
- Questions should test understanding, not just memorization
- Provide clear, educational answers
- Format as JSON with: question, answer, difficulty

Text: {text}

Generate 20 flashcards in JSON format:
"""

MCQ_PROMPT = """
Create exactly 20 multiple choice questions from the given text to test knowledge comprehension.

Requirements:
- Mix of difficulty: 7 Easy, 8 Medium, 5 Hard
- 4 options each (A, B, C, D)
- Only one correct answer per question
- Include detailed explanations for correct answers
- Cover important concepts from the text
- Format as JSON

Text: {text}

Generate 20 MCQs in JSON format with: question, options, correct_answer, explanation, difficulty:
"""

QA_PROMPT = """
You are a helpful study assistant. Answer the user's question based on the provided context from their study material.

Context: {context}

Question: {question}

Provide a clear, detailed answer based on the context. If the answer is not in the context, say so politely.

Answer:
"""