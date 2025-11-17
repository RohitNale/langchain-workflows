from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel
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

    # Define prompt templates for generating notes, quiz, and merging them
    prompt1 = PromptTemplate(
        template="Generate short and simple notes for the following {topic} ",
        input_variables=["topic"],
    )

    prompt2 = PromptTemplate(
        template="Generate 5 short question answer for the following {text} ",
        input_variables=["text"],
    )

    prompt3 = PromptTemplate(
        template="Merge the provided notes and quiz into a single document \n notes: {notes}, quiz: {quiz}",
    )

    # Create a parallel runnable chain for generating notes and quiz simultaneously
    parallel_chain = RunnableParallel({"notes": prompt1 | model | parser, "quiz": prompt2 | model | parser})

    # Create the merge chain for combining notes and quiz
    merge_chain = prompt3 | model | parser

    # Combine parallel and merge chains into a single chain
    chain = parallel_chain | merge_chain

    # Input text for generating notes and quiz
    text = """
    The **Great Barrier Reef** is the world's largest coral reef system, stretching for over 2,300 kilometers off the coast of Queensland, Australia. It is composed of billions of tiny organisms called **coral polyps**. This immense structure is so large it can be seen from outer space. The reef is vital to marine biodiversity, providing habitat for numerous species of fish, sea turtles, sharks, and dugongs. However, it faces significant threats from **climate change**, primarily due to rising sea temperatures leading to coral bleaching. Conservation efforts are crucial to its survival.
    """
    # Invoke the chain with the input text
    result = chain.invoke(text)

    # Print the final result containing notes and quiz
    print(result)


if __name__ == "__main__":
    main()
