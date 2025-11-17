from dotenv import load_dotenv  # Importing load_dotenv to load environment variables from a .env file
from langchain_core.output_parsers import StrOutputParser  # Importing StrOutputParser for parsing string outputs
from langchain_core.prompts import PromptTemplate  # Importing PromptTemplate to create prompts for the model
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
)  # Importing the ChatGoogleGenerativeAI class to interact with the Gemini model

from utils.timer import timer

# Load environment variables from .env file
load_dotenv()


@timer
def main():
    # Initialize the ChatGoogleGenerativeAI model with the specified model name
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

    # Define the first prompt template for generating a detailed report on the given topic
    prompt1 = PromptTemplate(template="Write detailed report on {topic}", input_variables=["topic"])

    # Define the second prompt template for summarizing the text into a 4-point summary
    prompt2 = PromptTemplate(template="Write a 4 point summary on the following {text}", input_variables=["text"])

    # Initialize the output parser
    parser = StrOutputParser()

    # Create a processing chain: prompt1 -> model -> parser -> prompt2 -> model -> parser
    chain = prompt1 | model | parser | prompt2 | model | parser

    # Invoke the chain with the topic "Indian Premier League" and store the result
    result = chain.invoke({"topic": "Indian Premier League"})

    # Print the final result
    print(result)


if __name__ == "__main__":
    main()
