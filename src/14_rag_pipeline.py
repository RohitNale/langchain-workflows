from dotenv import load_dotenv
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters.character import RecursiveCharacterTextSplitter

from utils.timer import timer

# Load environment variables from .env file
load_dotenv()


@timer
def main():
    # Step 1: Load the document from the specified file path
    loader = TextLoader("data/14_rag_doc.txt")
    documents = loader.load()

    # Step 2: Split the documents into smaller chunks for better processing
    # - chunk_size=500: Each chunk will have up to 500 characters
    # - chunk_overlap=50: Overlap of 50 characters between consecutive chunks to maintain context
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = text_splitter.split_documents(documents)

    # Step 3: Create embeddings using Google's Gemini embedding model
    # This converts text chunks into numerical vectors that can be searched
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

    # Step 4: Create a vector store (FAISS) from the documents and embeddings
    # FAISS is a library for efficient similarity search and clustering of dense vectors
    vectorstore = FAISS.from_documents(docs, embeddings)

    # Step 5: Create a retriever from the vector store
    # This allows us to retrieve relevant documents based on a query
    retriever = vectorstore.as_retriever()

    # Step 6: Initialize the language model (Google's Gemini 2.5 flash)
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

    # Step 7: Define the prompt template for the QA chain
    # This template tells the model how to format its response using the context and question
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an assistant for question-answering tasks. Use the following context to answer the question. If you don't know the answer, say that you don't know.",
            ),
            ("human", "Context: {context}\n\nQuestion: {input}"),
        ]
    )

    # Step 8: Create the document chain
    # This chain takes the retrieved documents and the user query to generate a response
    document_chain = create_stuff_documents_chain(model, prompt)

    # Step 9: Create the retrieval chain
    # This combines the retriever and document chain to form the complete RAG pipeline
    chain = create_retrieval_chain(retriever, document_chain)

    # Step 10: Execute the query
    query = "What are the key takeaways from the document?"

    response = chain.invoke({"input": query})

    # Print the final response
    for i in response:
        print(f"{i:<15}: {response[i]}")


if __name__ == "__main__":
    main()
