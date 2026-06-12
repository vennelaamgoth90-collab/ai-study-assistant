from translations import translations
import tempfile
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.llms import Ollama

st.set_page_config(
    page_title="AI Study Assistant",
    layout="wide"
)
language = st.sidebar.selectbox(
    "Choose Language",
    ["English", "Telugu", "Hindi"]
)

t = translations[language]
st.title(t["title"])

# Load Ollama Model
llm = Ollama(model="llama3")

uploaded_files = st.file_uploader(
    t["upload"],
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:

    all_docs = []

    for file in uploaded_files:

        temp_file = tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        )

        temp_file.write(file.read())
        temp_file.close()

        loader = PyPDFLoader(temp_file.name)
        docs = loader.load()

        all_docs.extend(docs)

    st.success("PDFs Uploaded Successfully")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(all_docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    retriever = vector_db.as_retriever()

    tab1, tab2, tab3, tab4 = st.tabs([
    "Ask Questions",
    "Summary",
    "Quiz",
    "Flashcards"
])

    # -------------------------
    # ASK QUESTIONS
    # -------------------------
    with tab1:

        question = st.text_input(
             t["question"]
        )

        if st.button("Get Answer"):

            docs = retriever.invoke(question)

            context = "\n".join(
                [doc.page_content for doc in docs]
            )

            prompt = f"""
            answer in {language} language.

            Context:
            {context}

            Question:
            {question}
            """

            answer = llm.invoke(prompt)

            st.write(answer)

    # -------------------------
    # SUMMARY
    # -------------------------
    with tab2:

        if st.button("Generate Summary"):

            text = all_docs[0].page_content[:5000]

            prompt = f"""
            generate a summary in {language}.

            {text}
            """

            summary = llm.invoke(prompt)

            st.write(summary)

    # -------------------------
    # QUIZ
    # -------------------------
    with tab3:

        if st.button("Generate Quiz"):

            text = all_docs[0].page_content[:5000]

            prompt = f"""
            generate 10 MCQs in {language}.

            Content:
            {text}
            """

            quiz = llm.invoke(prompt)

            st.write(quiz)

    # -------------------------
    # FLASHCARDS
    # -------------------------
    with tab4:

        if st.button("Generate Flashcards"):

            text = all_docs[0].page_content[:5000]

            prompt = f"""
            generate flashcards in {language}.

            Format:

            Q:
            A:

            Content:
            {text}
            """

            flashcards = llm.invoke(prompt)

            st.write(flashcards)

else:

    st.info("Upload PDF notes to begin.")

