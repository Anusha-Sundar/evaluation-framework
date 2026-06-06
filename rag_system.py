from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "llama-3.1-8b-instant"

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """Answer using only the provided context.
If the answer is not in the context, say 'I don't have enough information.'
Context: {context}"""),
    ("human", "{question}")
])


def format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def load_rag_system(chroma_dir: str) -> tuple:
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = Chroma(
        embedding_function=embeddings,
        persist_directory=chroma_dir
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    llm = ChatGroq(model=LLM_MODEL, temperature=0)
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | RAG_PROMPT | llm | StrOutputParser()
    )
    chain_with_sources = RunnableParallel(answer=chain, sources=retriever)
    return chain_with_sources, retriever


@traceable(name="rag_query", tags=["evaluation-framework"])
def traced_rag_call(question: str, chain) -> dict:
    result = chain.invoke(question)
    answer = result["answer"]
    sources = result["sources"]
    retrieval_context = [doc.page_content for doc in sources]
    run = get_current_run_tree()
    if run:
        run.metadata["has_answer"] = "don't have enough information" not in answer.lower()
        run.metadata["num_sources"] = len(sources)
    return {
        "question": question,
        "answer": answer,
        "retrieval_context": retrieval_context,
        "has_answer": "don't have enough information" not in answer.lower()
    }