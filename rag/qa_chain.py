from langchain_openai import ChatOpenAI
from langchain_classic.chains.retrieval_qa.base import RetrievalQA

def create_qa_chain(vectorstore, model_name="gpt-4o-mini", temperature=0, k=3):
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    llm = ChatOpenAI(model=model_name, temperature=temperature)
    qa = RetrievalQA.from_llm(llm=llm, retriever=retriever)
    return qa
