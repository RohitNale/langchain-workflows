from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from utils.timer import timer

# Load environment variables from .env file
load_dotenv()


@timer
def main():
    # Initialize Gemini model
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

    # Create the first prompt template for a detailed report
    template1 = PromptTemplate(template="Write detailed report on {topic}", input_variables=["topic"])
    # prompt1 = template1.invoke({"topic": "Indian Premier League"})
    # result1 = model.invoke(prompt1).content
    # print(result1)
    # print("-" * 30)

    # Create the second prompt template for a summary
    template2 = PromptTemplate(template="Write a 4 point summary on the following {text}", input_variables=["text"])
    # prompt2 = template2.invoke({"topic": str(result1)})
    # result2 = model.invoke(prompt2).content
    # print(result2)
    # print("-" * 30)

    # Output parser for string output
    parser = StrOutputParser()
    # Chain the steps together
    chain = template1 | model | parser | template2 | model | parser

    result = chain.invoke({"topic": "Indian Premier League"})

    print(result)

if __name__ == "__main__":
    main()
