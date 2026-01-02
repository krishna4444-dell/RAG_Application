# RAG_Application
Conversational AI using RAG (LangChain, Vector DBs).Built an end-to-end Retrieval-Augmented Generation (RAG) system to answer user queries from custom text data using LangChain and GPT-4o-mini
Objective::
  The objective of this project is to build a Conversational AI system capable of answering user questions based on a custom data source such as PDFs, text files, images, and JSON data. The system leverages Retrieval-Augmented Generation (RAG) to provide accurate, context-aware responses by combining document retrieval with Large Language Models (LLMs).

  Key Concepts::
  
  Conversational AI

Retrieval-Augmented Generation (RAG)

Vector Databases

Prompt Engineering

Large Language Models (LLMs)

Models Used::
Open-Source Models

DeepSeek

Mixtral

Zephyr

Dolly

LLaMA

Phi
(via Hugging Face, Unsloth, Replicate)

Proprietary Models::

OpenAI (GPT-4, GPT-4o-mini)

Google Gemini / PaLM

Microsoft Azure OpenAI

System Architecture (RAG Pipeline)::
Indexing Phase

Load the Data – Document Loaders (PDF, Text, JSON, Images)

Split the Data – Text Splitters

Embed the Data – Embedding Models

Store the Data – Vector Databases (Chroma, Pinecone)

Retrieval & Generation Phase::

Query embedding

Similarity search from Vector DB

Context injection into prompt

LLM generates final response

Framework & Tools::

Framework: LangChain

Vector Databases: Chroma, Pinecone

UI Interface: Gradio

Language: Python

Installation & Requirements::

requirements.txt

langchain
langchain-community
langchain-chroma
langchain-openai
chromadb
gradio
python-dotenv

Installation
pip install langchain langchain_community langchain_chroma gradio

Step-by-Step Implementation

Step 1: Document Loader

from langchain_community.document_loaders import TextLoader

loader = TextLoader("data/sample.txt")

documents = loader.load()

Step 2: Text Splitter

from langchain_text_splitters import CharacterTextSplitter

text_splitter = CharacterTextSplitter(
chunk_size=500,
chunk_overlap=50
)
chunks = text_splitter.split_documents(documents)

Step 3: Embedding & Vector Database

from langchain_openai import OpenAIEmbeddings

from langchain_chroma import Chroma

embeddings = OpenAIEmbeddings()

vector_db = Chroma.from_documents(
documents=chunks,
embedding=embeddings,
persist_directory="vectordb"
)

Step 4: Retriever Setup

retriever = vector_db.as_retriever(search_kwargs={"k": 3})

Step 5: RAG Chain (Retriever + LLM)

from langchain_openai import ChatOpenAI

from langchain_core.prompts import PromptTemplate

from langchain_core.output_parsers import StrOutputParser

from langchain_core.runnables import RunnablePassthrough


llm = ChatOpenAI(model="gpt-4o-mini")


prompt = PromptTemplate(
template="""
Answer the question using only the context below:
{context}


Question: {question}
""",
input_variables=["context", "question"]
)


rag_chain = (
{"context": retriever, "question": RunnablePassthrough()}
| prompt
| llm
| StrOutputParser()
)


response = rag_chain.invoke("What is this document about?")

print(response)

Prompt Engineering

Carefully designed prompts to:

Restrict hallucinations

Ensure answers are grounded in retrieved context

Improve response relevance and accuracy

LangChain Chaining

Connect document loader → splitter → embeddings → vector DB

Combine retriever with LLM using LangChain chains

Testing

Validate answers against source documents

Test multiple query types

Check retrieval accuracy and response quality

User Interface

Built using Gradio

Simple conversational chat interface

Displays AI-generated answers in real time

Future Improvements::

Support for multi-modal RAG (images + text)

Streaming responses

Memory-based conversations

Evaluation metrics for retrieval quality

Deployment on cloud (AWS / Azure / GCP)

Conclusion

This project demonstrates an end-to-end RAG-based Conversational AI system using LangChain, Vector Databases, and LLMs, enabling accurate question-answering over custom datasets.
