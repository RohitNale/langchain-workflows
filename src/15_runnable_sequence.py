from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence
from langchain_google_genai import ChatGoogleGenerativeAI

from utils.timer import timer

# Load environment variables from .env file
load_dotenv()


@timer
def main():
    # Define prompt templates for generating and explaining jokes
    prompt1 = PromptTemplate(template="Write a joke about a {topic}", input_variables=["topic"])
    prompt2 = PromptTemplate(template="Explain the following joke: \n {joke}", input_variables=["joke"])

    # Initialize the language model and output parser
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    parser = StrOutputParser()

    # Create a sequence of actions: generate a joke, explain it
    chain = RunnableSequence(prompt1, model, parser, prompt2, model, parser)
    result = chain.invoke({"topic": "Elephant"})

    # Print the final response
    print(result)


if __name__ == "__main__":
    main()
