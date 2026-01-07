import os
from dotenv import load_dotenv
from rag.loader import load_and_split
from rag.embeddings import create_embeddings
from rag.vectorstore import build_vectorstore
from rag.qa_chain import create_qa_chain

# Load environment variables
load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

# Load and split the resume
chunks = load_and_split("data/Yasir_Resume.md", chunk_size=8000, chunk_overlap=800)

# Create embeddings
embeddings = create_embeddings()

# Build vectorstore
vectorstore = build_vectorstore(chunks, embeddings)

# Create QA chain
qa = create_qa_chain(vectorstore)

# Ask questions
while True:
    query = input("Enter your question (or 'exit'): ")
    if query.lower() == "exit":
        break
    answer = qa.run(query)
    print("\nAnswer:", answer, "\n")
