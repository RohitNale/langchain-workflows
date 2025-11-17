# from langchain_community.retrievers import WikipediaRetriever
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from utils.timer import timer

# Load environment variables from .env file
load_dotenv()


@timer
def main():
    # Example code for using WikipediaRetriever (currently commented out)
    # retriever = WikipediaRetriever(top_k_results=2, lang="en")
    # query="Transformer"
    # docs=retriever.invoke(query)
    # for i, docs in enumerate(docs):
    #     print(i)
    #     print(docs.page_content)

    # Initialize embeddings using a pre-trained model from Hugging Face
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Define a list of documents to be added to the vector store
    documents = [
        Document(page_content="Langchain helps developers build LLM applications easily"),
        Document(page_content="Chroma is a vector database optimized for LLM based search"),
        Document(page_content="Embeddings converts text into high-dimensional vectors"),
        Document(page_content="OpenAI provides powerful embedding models"),
    ]

    # Create a vector store from the documents using Chroma
    vector_store = Chroma.from_documents(
        embedding=embeddings,
        documents=documents,
        collection_name="sample",
    )

    # Set up the retriever from the vector store, specifying search parameters
    retriever = vector_store.as_retriever(search_kwards={"k": 1})
    query = "What does embeddings do?"
    result = retriever.invoke(query)
    print(result)


if __name__ == "__main__":
    main()
