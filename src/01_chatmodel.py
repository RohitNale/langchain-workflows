from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from utils.timer import timer

# Load environment variables from .env file
load_dotenv()


@timer
def main():
    # Initialize the Gemini model with the specified version
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    # Define the prompt/question to ask the model
    prompt = "What is the capital of India?"
    # Invoke the model with the prompt and get the result
    result = model.invoke(prompt)

    # Print the content of the model's response
    print(result.content)


if __name__ == "__main__":
    main()
