import streamlit as st
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.pdf_loader import PDFLoader
from backend.embeddings import EmbeddingManager
from backend.retriever import ContentRetriever
from backend.generator import ContentGenerator
import json
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="StudyMind AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
.main-header {
    font-size: 3rem;
    color: #2E86AB;
    text-align: center;
    margin-bottom: 2rem;
}
.sub-header {
    font-size: 1.5rem;
    color: #A23B72;
    margin: 1rem 0;
}
.flashcard {
    background-color: #f0f2f6;
    padding: 1rem;
    border-radius: 10px;
    margin: 0.5rem 0;
    border-left: 4px solid #2E86AB;
}
.mcq-question {
    background-color: #f8f9fa;
    padding: 1rem;
    border-radius: 8px;
    margin: 1rem 0;
}
.correct-answer {
    color: #28a745;
    font-weight: bold;
}
.wrong-answer {
    color: #dc3545;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# Initialize session state
def init_session_state():
    if 'pdf_processed' not in st.session_state:
        st.session_state.pdf_processed = False
    if 'chunks' not in st.session_state:
        st.session_state.chunks = []
    if 'full_text' not in st.session_state:
        st.session_state.full_text = ""
    if 'notes' not in st.session_state:
        st.session_state.notes = ""
    if 'flashcards' not in st.session_state:
        st.session_state.flashcards = []
    if 'mcqs' not in st.session_state:
        st.session_state.mcqs = []
    if 'quiz_answers' not in st.session_state:
        st.session_state.quiz_answers = {}
    if 'quiz_submitted' not in st.session_state:
        st.session_state.quiz_submitted = False

@st.cache_resource
def load_models():
    """Load and cache the models"""
    pdf_loader = PDFLoader()
    embedding_manager = EmbeddingManager()
    content_generator = ContentGenerator()
    return pdf_loader, embedding_manager, content_generator

def main():
    init_session_state()
    
    # Load models
    pdf_loader, embedding_manager, content_generator = load_models()
    
    # Header
    st.markdown('<h1 class="main-header">🧠 StudyMind AI</h1>', unsafe_allow_html=True)
    st.markdown("### Transform your PDFs into comprehensive study materials")
    
    # Sidebar
    with st.sidebar:
        st.markdown("### 📚 Upload PDF")
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type="pdf",
            help="Upload any PDF document to generate study materials"
        )
        
        if uploaded_file and not st.session_state.pdf_processed:
            with st.spinner("Processing PDF..."):
                try:
                    # Extract text
                    text = pdf_loader.extract_text_from_pdf(uploaded_file)
                    st.session_state.full_text = text
                    
                    # Create chunks
                    chunks = pdf_loader.chunk_text(text)
                    st.session_state.chunks = chunks
                    
                    # Build embeddings
                    embedding_manager.build_faiss_index(chunks)
                    
                    st.session_state.pdf_processed = True
                    st.success(f"✅ PDF processed successfully!")
                    st.info(f"📄 Pages processed with {len(chunks)} text chunks")
                    
                except Exception as e:
                    st.error(f"Error processing PDF: {str(e)}")
        
        # Clear button
        if st.button("🗑️ Clear All", type="secondary", width="stretch"):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()
    
    if not st.session_state.pdf_processed:
        st.info("👆 Please upload a PDF file to get started!")
        return
    
    # Main content tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📝 Generate Notes", 
        "🔄 Flashcards", 
        "❓ MCQ Test", 
        "💬 Q&A Chat",
        "📊 Study Dashboard"
    ])
    
    # Tab 1: Notes Generation
    with tab1:
        st.markdown('<h2 class="sub-header">📝 Study Notes</h2>', unsafe_allow_html=True)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            if st.button("Generate Notes", type="primary", width="stretch"):
                with st.spinner("Generating comprehensive study notes..."):
                    try:
                        retriever = ContentRetriever(embedding_manager)
                        content = retriever.get_relevant_content_for_notes(st.session_state.chunks)
                        notes = content_generator.generate_notes(content)
                        st.session_state.notes = notes
                    except Exception as e:
                        st.error(f"Error generating notes: {str(e)}")
        
        with col2:
            if st.session_state.notes and st.button("📥 Export Notes", width="stretch"):
                st.download_button(
                    label="Download Notes as Markdown",
                    data=st.session_state.notes,
                    file_name="study_notes.md",
                    mime="text/markdown"
                )
        
        if st.session_state.notes:
            st.markdown("### Generated Study Notes")
            st.markdown(st.session_state.notes)
    
    # Tab 2: Flashcards
    with tab2:
        st.markdown('<h2 class="sub-header">🔄 Flashcards</h2>', unsafe_allow_html=True)
        
        if st.button("Generate Flashcards", type="primary", width="stretch"):
            with st.spinner("Creating flashcards..."):
                try:
                    retriever = ContentRetriever(embedding_manager)
                    content = retriever.get_content_for_flashcards(st.session_state.chunks)
                    flashcards = content_generator.generate_flashcards(content)
                    st.session_state.flashcards = flashcards
                except Exception as e:
                    st.error(f"Error generating flashcards: {str(e)}")
        
        if st.session_state.flashcards:
            st.markdown(f"### 📚 Generated {len(st.session_state.flashcards)} Flashcards")
            
            # Group by difficulty
            easy_cards = [card for card in st.session_state.flashcards if card.get('difficulty') == 'Easy']
            medium_cards = [card for card in st.session_state.flashcards if card.get('difficulty') == 'Medium']
            hard_cards = [card for card in st.session_state.flashcards if card.get('difficulty') == 'Hard']
            
            # Display tabs for each difficulty
            easy_tab, medium_tab, hard_tab = st.tabs([
                f"🟢 Easy ({len(easy_cards)})",
                f"🟡 Medium ({len(medium_cards)})",
                f"🔴 Hard ({len(hard_cards)})"
            ])
            
            with easy_tab:
                for i, card in enumerate(easy_cards):
                    with st.expander(f"Card {i+1}: {card['question'][:50]}..."):
                        st.markdown(f"**Q:** {card['question']}")
                        st.markdown(f"**A:** {card['answer']}")
            
            with medium_tab:
                for i, card in enumerate(medium_cards):
                    with st.expander(f"Card {i+1}: {card['question'][:50]}..."):
                        st.markdown(f"**Q:** {card['question']}")
                        st.markdown(f"**A:** {card['answer']}")
            
            with hard_tab:
                for i, card in enumerate(hard_cards):
                    with st.expander(f"Card {i+1}: {card['question'][:50]}..."):
                        st.markdown(f"**Q:** {card['question']}")
                        st.markdown(f"**A:** {card['answer']}")
    
    # Tab 3: MCQ Test
    with tab3:
        st.markdown('<h2 class="sub-header">❓ MCQ Knowledge Test</h2>', unsafe_allow_html=True)
        
        if not st.session_state.mcqs:
            if st.button("Generate MCQ Test", type="primary", width="stretch"):
                with st.spinner("Creating MCQ test..."):
                    try:
                        retriever = ContentRetriever(embedding_manager)
                        content = retriever.get_content_for_mcq(st.session_state.chunks)
                        mcqs = content_generator.generate_mcqs(content)
                        st.session_state.mcqs = mcqs
                        st.session_state.quiz_submitted = False
                        st.session_state.quiz_answers = {}
                    except Exception as e:
                        st.error(f"Error generating MCQs: {str(e)}")
        
        if st.session_state.mcqs:
            if not st.session_state.quiz_submitted:
                st.markdown("### 📝 Answer all 20 questions:")
                
                with st.form("mcq_form"):
                    answers = {}
                    for i, mcq in enumerate(st.session_state.mcqs):
                        st.markdown(f"**Question {i+1}** ({mcq.get('difficulty', 'Medium')})")
                        st.markdown(f"{mcq['question']}")

                        answer = st.radio(
                            f"Select your answer for Question {i+1}:",
                            options=list(mcq['options'].values()),
                            key=f"q_{i}",
                            label_visibility="collapsed",
                            index=None  # ✅ no default option
                        )
                        answers[i] = answer
                    
                    submitted = st.form_submit_button("Submit Test", type="primary", width="stretch")
                    
                    if submitted:
                        st.session_state.quiz_answers = answers
                        st.session_state.quiz_submitted = True
                        st.rerun()
            
            else:
                # Show results
                st.markdown("### 📊 Test Results")
                
                correct_answers = 0
                total_questions = len(st.session_state.mcqs)
                
                for i, mcq in enumerate(st.session_state.mcqs):
                    user_answer = st.session_state.quiz_answers.get(i, "")
                    correct_option_text = mcq['options'][mcq['correct_answer']]
                    is_correct = user_answer == correct_option_text
                    
                    if is_correct:
                        correct_answers += 1
                    
                    with st.expander(f"Question {i+1} - {'✅ Correct' if is_correct else '❌ Incorrect'}", expanded=not is_correct):
                        st.markdown(f"**Question:** {mcq['question']}")
                        st.markdown(f"**Your Answer:** {user_answer}")
                        
                        if is_correct:
                            st.markdown('<p class="correct-answer">✅ Correct!</p>', unsafe_allow_html=True)
                        else:
                            st.markdown(f'<p class="wrong-answer">❌ Incorrect. Correct answer: {correct_option_text}</p>', unsafe_allow_html=True)
                        
                        st.markdown(f"**Explanation:** {mcq['explanation']}")
                
                # Score summary
                score_percentage = (correct_answers / total_questions) * 100
                st.markdown("---")
                st.markdown(f"### 🎯 Final Score: {correct_answers}/{total_questions} ({score_percentage:.1f}%)")
                
                if score_percentage >= 80:
                    st.success("🎉 Excellent! You have a great understanding of the material!")
                elif score_percentage >= 60:
                    st.warning("👍 Good job! Review the incorrect answers to improve further.")
                else:
                    st.error("📚 Keep studying! Review the material and try again.")
                
                if st.button("🔄 Retake Test", width="stretch"):
                    st.session_state.quiz_submitted = False
                    st.session_state.quiz_answers = {}
                    st.rerun()
    
    # Tab 4: Q&A Chat
    with tab4:
        st.markdown('<h2 class="sub-header">💬 Ask Questions</h2>', unsafe_allow_html=True)
        st.markdown("Ask any question about your uploaded PDF content:")
        
        # Initialize chat history
        if 'chat_history' not in st.session_state:
            st.session_state.chat_history = []
        
        # Question input
        question = st.text_input("Your question:", placeholder="What is the main concept discussed in chapter 1?")
        
        col1, col2 = st.columns([1, 4])
        with col1:
            ask_button = st.button("Ask", type="primary", width="stretch")
        with col2:
            if st.button("Clear Chat", width="stretch"):
                st.session_state.chat_history = []
                st.rerun()
        
        if ask_button and question:
            with st.spinner("Searching for answer..."):
                try:
                    retriever = ContentRetriever(embedding_manager)
                    context = retriever.search_for_qa(question, top_k=3)
                    answer = content_generator.generate_qa_response(question, context)
                    
                    # Add to chat history
                    st.session_state.chat_history.append({
                        "question": question,
                        "answer": answer
                    })
                    
                except Exception as e:
                    st.error(f"Error generating answer: {str(e)}")
        
        # Display chat history
        if st.session_state.chat_history:
            st.markdown("### 💭 Chat History")
            for i, chat in enumerate(reversed(st.session_state.chat_history)):
                with st.container():
                    st.markdown(f"**Q{len(st.session_state.chat_history)-i}:** {chat['question']}")
                    st.markdown(f"**A:** {chat['answer']}")
                    st.markdown("---")
    
    # Tab 5: Study Dashboard
    with tab5:
        st.markdown('<h2 class="sub-header">📊 Study Dashboard</h2>', unsafe_allow_html=True)
        
        # PDF Information
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("📄 Text Chunks", len(st.session_state.chunks))
        
        with col2:
            if st.session_state.notes:
                notes_length = len(st.session_state.notes.split())
                st.metric("📝 Notes Words", notes_length)
            else:
                st.metric("📝 Notes Words", 0)
        
        with col3:
            st.metric("🔄 Flashcards Generated", len(st.session_state.flashcards))
        
        # Progress tracking
        progress_data = {
            'Task': ['Notes Generated', 'Flashcards Created', 'MCQ Test Taken', 'Q&A Used'],
            'Status': [
                'Completed' if st.session_state.notes else 'Pending',
                'Completed' if st.session_state.flashcards else 'Pending',
                'Completed' if st.session_state.quiz_submitted else 'Pending',
                'Used' if st.session_state.get('chat_history') else 'Not Used'
            ]
        }
        
        df = pd.DataFrame(progress_data)
        st.markdown("### 📈 Study Progress")
        st.dataframe(df, use_container_width=True)
        
        # Quick Actions
        st.markdown("### ⚡ Quick Actions")
        action_col1, action_col2, action_col3 = st.columns(3)
        
        with action_col1:
            if st.button("🚀 Generate All", width="stretch"):
                with st.spinner("Generating all study materials..."):
                    try:
                        retriever = ContentRetriever(embedding_manager)
                        
                        # Generate notes
                        if not st.session_state.notes:
                            content = retriever.get_relevant_content_for_notes(st.session_state.chunks)
                            st.session_state.notes = content_generator.generate_notes(content)
                        
                        # Generate flashcards
                        if not st.session_state.flashcards:
                            content = retriever.get_content_for_flashcards(st.session_state.chunks)
                            st.session_state.flashcards = content_generator.generate_flashcards(content)
                        
                        # Generate MCQs
                        if not st.session_state.mcqs:
                            content = retriever.get_content_for_mcq(st.session_state.chunks)
                            st.session_state.mcqs = content_generator.generate_mcqs(content)
                        
                        st.success("✅ All study materials generated successfully!")
                        st.rerun()
                        
                    except Exception as e:
                        st.error(f"Error generating materials: {str(e)}")
        
        with action_col2:
            if st.session_state.notes:
                # Export all materials
                all_materials = f"""# StudyMind AI - Complete Study Package

## 📝 Study Notes
{st.session_state.notes}

## 🔄 Flashcards Summary
Total Flashcards: {len(st.session_state.flashcards)}
"""
                if st.session_state.flashcards:
                    for i, card in enumerate(st.session_state.flashcards):
                        all_materials += f"\n### Card {i+1} ({card.get('difficulty', 'Medium')})\n"
                        all_materials += f"**Q:** {card['question']}\n"
                        all_materials += f"**A:** {card['answer']}\n"
                
                if st.session_state.mcqs:
                    all_materials += f"\n\n## ❓ MCQ Questions\nTotal Questions: {len(st.session_state.mcqs)}\n"
                    for i, mcq in enumerate(st.session_state.mcqs):
                        all_materials += f"\n### Question {i+1} ({mcq.get('difficulty', 'Medium')})\n"
                        all_materials += f"{mcq['question']}\n"
                        for key, value in mcq['options'].items():
                            all_materials += f"{key}. {value}\n"
                        all_materials += f"**Correct Answer:** {mcq['correct_answer']}\n"
                        all_materials += f"**Explanation:** {mcq['explanation']}\n"
                
                st.download_button(
                    label="📦 Export All Materials",
                    data=all_materials,
                    file_name="complete_study_package.md",
                    mime="text/markdown",
                    use_container_width=True
                )
        
        with action_col3:
            if st.button("📊 Study Stats", width="stretch"):
                st.info(f"""
                **Study Session Summary:**
                - PDF Text Length: {len(st.session_state.full_text.split())} words
                - Text Chunks: {len(st.session_state.chunks)}
                - Notes Generated: {'Yes' if st.session_state.notes else 'No'}
                - Flashcards: {len(st.session_state.flashcards)}
                - MCQ Test: {'Taken' if st.session_state.quiz_submitted else 'Not Taken'}
                - Chat Questions: {len(st.session_state.get('chat_history', []))}
                """)

if __name__ == "__main__":
    main()
