from typing import Literal

from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableBranch, RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from utils.timer import timer

# Load environment variables from .env file
load_dotenv()


# Define a Feedback class to model the sentiment analysis output
class Feedback(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(description="The sentiment of the feedback provided")


@timer
def main():
    # Initialize the Google Generative AI model
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

    # Initialize output parsers for processing model responses
    parser = StrOutputParser()

    # Create a Pydantic output parser instance for the Feedback model
    parser2 = PydanticOutputParser(pydantic_object=Feedback)

    # Prompt template for classifying sentiment of the feedback
    prompt1 = PromptTemplate(
        template="Classify the sentiment of following feedback text into positive or negative {feedback} and provide the response in following format: {response_format}",
        input_variables=["feedback"],
        partial_variables={"response_format": parser2.get_format_instructions()},
    )

    # Prompt template for generating a response to positive feedback
    prompt2 = PromptTemplate(
        template="write an appropriate response to this positive feedback {feedback} ",
        input_variables=["feedback"],
    )

    # Prompt template for generating a response to negative feedback
    prompt3 = PromptTemplate(
        template="write an appropriate response to this negative feedback {feedback}",
        input_variables=["feedback"],
    )

    # Define the chain for classifying feedback sentiment
    classifier_chain = prompt1 | model | parser2

    # Define branches for responding to positive or negative feedback
    branch_chain = RunnableBranch(
        (lambda x: x.sentiment == "positive", prompt2 | model | parser),
        (lambda x: x.sentiment == "negative", prompt3 | model | parser),
        RunnableLambda(lambda x: "No valid sentiment found"),
    )

    # Combine the classifier chain and branch chain into a single chain
    chain = classifier_chain | branch_chain

    result = chain.invoke({"feedback": "The phone is actually amazing"})

    # Print the final result
    print(result)


if __name__ == "__main__":
    main()
