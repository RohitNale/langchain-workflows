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
    # Initialize the Google Generative AI model
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

    # Initialize the output parser
    parser = StrOutputParser()

    # Define the prompt template for translation
    prompt = PromptTemplate.from_template("Translate the following text into {language}: \n\n{text}")

    # Create a sequence of runnable steps: prompt -> model -> parser
    chain = RunnableSequence(
        first=prompt,
        middle=[model],  # List of steps between the first and last
        last=parser,
    )

    # Define the text to be translated
    text = {"language": "French", "text": "The sun is shining brightly today."}

    result = chain.invoke(text)

    # Print the translation result
    print(result)


if __name__ == "__main__":
    main()
