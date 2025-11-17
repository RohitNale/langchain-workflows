from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from utils.timer import timer

# Load environment variables from .env file
load_dotenv()


# Define a Pydantic model for person
class Person(BaseModel):
    city: str = Field(description="the city where the person lives")
    age: int = Field(gt=18, lt=100, description="The person's age, must be greater than 18")
    name: str = Field(description="The person's full name")


@timer
def main():
    # Initialize the ChatGoogleGenerativeAI model
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

    # Initialize the output parser with the Person model
    parser = PydanticOutputParser(pydantic_object=Person)

    # Define the prompt template
    template = PromptTemplate(
        template="give me the name, age and city of a fictional {place} person. Make sure the age is greaer than 18 and less than 100. Return the response in following format:{response_format}",
        input_variables=["place"],
        partial_variables={"response_format": parser.get_format_instructions},
    )

    # Combine the template, model, and parser into a chain
    chain = template | model | parser

    # Invoke the chain with the place as "India"
    result = chain.invoke({"place": "India"})

    # Print the result
    print(result)


if __name__ == "__main__":
    main()
