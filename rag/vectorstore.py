from langchain_chroma import Chroma

def build_vectorstore(chunks, embeddings, persist_directory="./chroma_db"):
    vectorstore = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    return vectorstore

def load_vectorstore(embeddings, persist_directory="./chroma_db"):
    return Chroma(persist_directory=persist_directory, embedding=embeddings)
