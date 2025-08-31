from typing_extensions import TypedDict, List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from .config import vector_store, llm
from .prompts import contract_prompt

class State(TypedDict):
    question: str
    context: List[Document]
    answer: str

# Splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", ".", " ", ""]
)

def index_docs(docs: List[Document], user_id: str, pdf_id: str):
    """
    Index documents into Pinecone with metadata for user + pdf separation
    """
    all_splits = text_splitter.split_documents(docs)
    
    # Attach metadata for each chunk
    for d in all_splits:
        if not d.metadata:
            d.metadata = {}
        d.metadata["user_id"] = user_id
        d.metadata["pdf_id"] = pdf_id
    
    vector_store.add_documents(all_splits)

def retrieve(question:str, user_id: str, pdf_id: str):
    """
    Retrieve chunks only for a given user and pdf
    """
    retrieved_docs = vector_store.similarity_search(
        query=question,
        k=5,
        filter={"user_id": user_id, "pdf_id": pdf_id}  # restrict search
    )
    return retrieved_docs

def generate(question:str, context: List[Document]):
    # Combine retrieved chunk contents
    docs_content = "\n\n".join(
        f"{doc.page_content}"  # no page metadata used
        for doc in context
    )

    # Prepare messages for the LLM using your prompt
    messages = contract_prompt.invoke({
        "question": question,
        "context": docs_content
    })

    # Get LLM response
    response = llm.invoke(messages)

    # Add disclaimer
    disclaimer = "\n\n⚠️ Note: This is an AI-generated summary and not legal advice."
    return response.content + disclaimer


def answer_question(question: str, user_id: str, pdf_id: str) -> str:
    """
    Full pipeline: retrieve relevant chunks and generate answer
    """
    # Step 1: Retrieve relevant chunks
    retrieval_result = retrieve(question, user_id, pdf_id)
    
    # Step 2: Generate answer using retrieved chunks
    generation_result = generate(question, retrieval_result)
    
    return generation_result

