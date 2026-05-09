from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from config import OPENAI_API_KEY, LLM_MODEL, TEMPERATURE

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def build_qa_chain(retriever):
    llm = ChatOpenAI(
        model=LLM_MODEL,
        temperature=TEMPERATURE,
        openai_api_key=OPENAI_API_KEY
    )

    prompt = ChatPromptTemplate.from_template("""
    Answer the question based only on the context below.
    If you don't know the answer, say "I don't know."

    Context: {context}

    Question: {question}
    """)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain

def get_answer(qa_chain, question):
    answer = qa_chain.invoke(question)
    return answer, []