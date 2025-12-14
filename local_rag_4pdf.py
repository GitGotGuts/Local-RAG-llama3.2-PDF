import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

FILE_PATH = "codes2-1/rag_project/Surviving_sepsis_guidelines.pdf"
MODEL_NAME = "llama3.2"

def main():
    loader = PyPDFLoader(FILE_PATH)
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap = 200)
    splits = text_splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name = "all-MiniLM-L6-v2")

    vectorstore = Chroma.from_documents(documents = splits, embedding = embeddings)
    retriever = vectorstore.as_retriever()

    llm = ChatOllama(model=MODEL_NAME)

    template = """Answer the question based ONLY on the following context:
    {context}

    Question: {question}
    """
    prompt = ChatPromptTemplate.from_template(template)
    
    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    print("\n--- System Ready. Type 'exit' to quit. ---")
    while True:
        query = input("\nAsk a question about your PDF: ")
        if query.lower() == "exit":
            break
        
        print("\nThinking...")
        response = rag_chain.invoke(query)
        print(f"\nAnswer: {response}")
    
    vectorstore.delete_collection()

if __name__ == "__main__":
    main()
