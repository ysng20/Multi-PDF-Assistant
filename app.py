# Import necessary libraries for the application
import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import google.generativeai as genai
from langchain.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv

# Load environment variables and configure API
load_dotenv()
os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

def get_pdf_text(pdf_docs):
    # Extract all text content from uploaded PDF files
    content=""
    for doc in pdf_docs:
        reader= PdfReader(doc)
        # Loop through each page and extract text
        for pg in reader.pages:
            content+= pg.extract_text()
    return  content

def get_text_chunks(text):
    # Split text into smaller chunks for better processing
    splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
    segments = splitter.split_text(text)
    return segments

def get_vector_store(text_chunks):
    # Create vector embeddings and save them locally
    embed_model = GoogleGenerativeAIEmbeddings(model = "models/embedding-001")
    vec_db = FAISS.from_texts(text_chunks, embedding=embed_model)
    vec_db.save_local("faiss_index")

def get_conversational_chain():
    # Set up the AI conversation chain with custom prompt
    prompt_template = """
    Answer the question as detailed as possible from the provided context, make sure to provide all the details, if the answer is not in
    provided context just say, "answer is not available in the context", don't provide the wrong answer\n\n
    Context:\n {context}?\n
    Question: \n{question}\n

    Answer:
    """

    # Initialize the Gemini AI model
    ai_model = ChatGoogleGenerativeAI(model="gemini-pro",
                             temperature=0.3)

    # Create prompt with variables for context and question
    prompt = PromptTemplate(template = prompt_template, input_variables = ["context", "question"])
    qa_chain = load_qa_chain(ai_model, chain_type="stuff", prompt=prompt)

    return qa_chain

def user_input(user_question):
    # Process user question and return answer from PDF content
    embed_model = GoogleGenerativeAIEmbeddings(model = "models/embedding-001")
    
    # Load saved vector database
    loaded_db = FAISS.load_local("faiss_index", embed_model)
    # Find similar documents to the question
    similar_docs = loaded_db.similarity_search(user_question)

    # Get the QA chain
    qa_chain = get_conversational_chain()

    # Generate response from the chain
    result = qa_chain(
        {"input_documents":similar_docs, "question": user_question}
        , return_only_outputs=True)

    print(result)
    st.write("Reply: ", result["output_text"])

def main():
    # Set up the main application interface
    st.set_page_config("Chat PDF")
    st.header("Chat with PDF using Gemini")

    # Text input for user's question
    user_query = st.text_input("Ask a Question from the PDF Files")

    # Process the question when entered
    if user_query:
        user_input(user_query)

    # Sidebar for file upload
    with st.sidebar:
        st.title("Menu:")
        uploaded_files = st.file_uploader("Upload your PDF Files and Click on the Submit & Process Button", accept_multiple_files=True)
        # Process uploaded PDFs when button is clicked
        if st.button("Submit & Process"):
            with st.spinner("Processing..."):
                extracted_text = get_pdf_text(uploaded_files)
                text_segments = get_text_chunks(extracted_text)
                get_vector_store(text_segments)
                st.success("Done")

if __name__ == "__main__":
    main()