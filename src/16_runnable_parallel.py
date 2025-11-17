from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnableSequence
from langchain_google_genai import ChatGoogleGenerativeAI

from utils.timer import timer

# Load environment variables from .env file
load_dotenv()


@timer
def main():
    # Define prompts for tweet and LinkedIn post generation
    prompt1 = PromptTemplate(template="Generate a tweet about {topic}", input_variables=["topic"])
    prompt2 = PromptTemplate(template="Generate a LinkedIn post about {topic}", input_variables=["topic"])

    # Initialize the language model and output parser
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    parser = StrOutputParser()

    # Create a parallel runnable chain for generating tweet and LinkedIn post
    chain = RunnableParallel(
        {
            "tweet": RunnableSequence(prompt1, model, parser),
            "linkedIn": RunnableSequence(prompt2, model, parser),
        }
    )

    # Invoke the chain with the topic "Langchain"
    result = chain.invoke({"topic": "Langchain"})

    # Print the final response
    for i in result:
        print(f"{i:<10}: {result}")

if __name__ == "__main__":
    main()
