import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from pypdf import PdfReader
import docx

# Helper function to extract plain text from a PDF file
def extract_text_from_pdf(file):
    pdf_reader = PdfReader(file)
    text = ""
    for page in pdf_reader.pages:
        if page.extract_text():
            text += page.extract_text() + "\n"
    return text

# Helper function to extract plain text from a Word (.docx) file
def extract_text_from_docx(file):
    doc = docx.Document(file)
    text = ""
    for para in doc.paragraphs:
        text += para.text + "\n"
    return text

# Set page configuration
st.set_page_config(page_title="ATS Resume Screener", page_icon="📄", layout="centered")

st.title("🎯 AI-Powered Resume Screening System")
st.write("Match resumes against job descriptions instantly using NLP and Cosine Similarity.")

st.divider()

# Step 1: Paste Job Description
st.subheader("📋 Step 1: Paste the Job Description")
job_description = st.text_area("Enter the job requirements and keywords here:", height=150, 
                               placeholder="e.g., Looking for an Electronics Engineer skilled in VLSI, Verilog, and Embedded Systems...")

st.divider()

# Step 2: Upload or Paste Resume
st.subheader("📄 Step 2: Provide the Candidate Resume")

# Let user choose between file upload or copy-pasting
input_type = st.radio("Choose input method:", ("Upload Document (PDF / DOCX)", "Paste Raw Text Manually"))

resume_text = ""

if input_type == "Upload Document (PDF / DOCX)":
    uploaded_file = st.file_uploader("Upload candidate resume file:", type=["pdf", "docx"])
    if uploaded_file is not None:
        try:
            with st.spinner("Reading document structure..."):
                if uploaded_file.name.endswith('.pdf'):
                    resume_text = extract_text_from_pdf(uploaded_file)
                elif uploaded_file.name.endswith('.docx'):
                    resume_text = extract_text_from_docx(uploaded_file)
            
            if resume_text.strip():
                st.success(f"✅ Successfully loaded: **{uploaded_file.name}**")
            else:
                st.error("⚠️ The document appears to be empty or unreadable.")
        except Exception as e:
            st.error(f"❌ Error extracting text: {e}")
else:
    resume_text = st.text_area("Enter the full text of the resume here:", height=200,
                               placeholder="e.g., Rahul Kumar - M.Tech Graduate. Core competencies: Signal processing, Verilog, Embedded Systems...")

st.divider()

# Step 3: Screening Action Button
if st.button("🔍 Match Resume & Calculate Score", type="primary"):
    if not job_description.strip() or not resume_text.strip():
        st.error("⚠️ Please ensure both the Job Description and Resume sections are filled out.")
    else:
        with st.spinner("Processing text and running NLP similarity algorithms..."):
            # 1. Combine texts for the vectorizer
            text_corpus = [job_description, resume_text]
            
            # 2. Initialize TF-IDF Vectorizer
            vectorizer = TfidfVectorizer(stop_words='english')
            tfidf_matrix = vectorizer.fit_transform(text_corpus)
            
            # 3. Compute Cosine Similarity
            similarity_matrix = cosine_similarity(tfidf_matrix[0], tfidf_matrix[1])
            match_percentage = float(similarity_matrix[0][0]) * 100
            
            # 4. Display results cleanly
            st.subheader("📊 Match Results")
            
            if match_percentage >= 75:
                st.success(f"🔥 Strong Match: **{match_percentage:.2f}%**")
                st.balloons()
            elif match_percentage >= 40:
                st.warning(f"⚖️ Partial Match: **{match_percentage:.2f}%**")
            else:
                st.error(f"❌ Low Match: **{match_percentage:.2f}%**")
                
            st.progress(int(match_percentage))
            
            st.info("""
            **How this was calculated:** The parser extracted the underlying raw text from your document, applied a **TF-IDF vectorizer** to weigh critical technical keywords, and computed the geometric angle comparison using **Cosine Similarity**.
            """)