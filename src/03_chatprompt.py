from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from utils.timer import timer

# Load environment variables from .env file
load_dotenv()


@timer
def main():
    # Initialize Gemini model
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    # Create a chat prompt template with system and human messages
    chat_template = ChatPromptTemplate(
        [
            ("system", "You are a helpful {domain} expert."),
            ("human", "Explain in simple terms, the concept of {topic}."),
        ]
    )

    # Prepare the prompt with specific variables
    prompt = chat_template.invoke({"domain": "quantum physics", "topic": "black hole"})
    # print(prompt)
    # Get the model's response to the prompt
    result = model.invoke(prompt)
    # Print the model's response content
    print(result.content)


if __name__ == "__main__":
    main()
