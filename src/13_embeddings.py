from dotenv import load_dotenv  # Importing load_dotenv to load environment variables from a .env file
from langchain_huggingface import HuggingFaceEmbeddings  # Importing HuggingFaceEmbeddings for embedding texts
from sklearn.metrics.pairwise import cosine_similarity  # Importing cosine_similarity to calculate similarity scores

from utils.timer import timer

# Load environment variables from .env file
load_dotenv()


@timer
def main():
    # Model configuration
    model_name = "sentence-transformers/all-mpnet-base-v2"  # Name of the pre-trained model to use
    model_kwargs = {"device": "cpu"}  # Additional model parameters, e.g., device to run the model on
    encode_kwargs = {"normalize_embeddings": False}  # Parameters for embedding generation
    hf = HuggingFaceEmbeddings(
        model_name=model_name, model_kwargs=model_kwargs, encode_kwargs=encode_kwargs
    )  # Initializing the HuggingFaceEmbeddings object

    # Texts for similarity comparison
    text = "Delhi is the capital of India"  # The query text
    documents = [
        "Delhi is the capital of India",
        "Kolkata is the capital of West Bengal",
        "Paris is the capital of France",
        "I love Pizza",
    ]  # List of document texts

    result_txt = hf.embed_query(text)  # Generate embedding for the query text
    result_doc = hf.embed_documents(documents)  # Generate embeddings for the document texts
    score = cosine_similarity([result_txt], result_doc)  # Calculate cosine similarity between query and documents
    print(score)  # Print the similarity scores


if __name__ == "__main__":
    main()
