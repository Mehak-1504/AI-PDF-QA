import streamlit as st
from PyPDF2 import PdfReader
from transformers import pipeline

# Load QA model once
@st.cache_resource
def load_qa_pipeline():
    return pipeline("question-answering", model="distilbert-base-uncased-distilled-squad")

qa_pipeline = load_qa_pipeline()

def extract_text_from_pdf(uploaded_file):
    pdf_reader = PdfReader(uploaded_file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text() + "\n"
    return text

def answer_question(question, context):
    try:
        ans = qa_pipeline(question=question, context=context)
        return ans.get("answer", "No clear answer found")
    except Exception as e:
        return f"Error: {str(e)}"

def main():
    st.title("📄 AI PDF Q&A")
    st.write("Upload a PDF (Resume, Research Paper, Report, etc.) and ask questions!")

    uploaded_file = st.file_uploader("Upload your PDF", type=["pdf"])
    
    if uploaded_file is not None:
        # Extract PDF text
        text = extract_text_from_pdf(uploaded_file)
        
        st.subheader("🔍 Preview Extracted Text")
        st.text_area("Extracted Text", text[:2000] + "..." if len(text) > 2000 else text, height=250)

        # Ask questions
        st.subheader("Ask a question about the PDF:")
        question = st.text_input("Enter your question here...")

        if question:
            answer = answer_question(question, text)
            st.markdown(f"📌 **Answer:** {answer}")

if __name__ == "__main__":
    main()
