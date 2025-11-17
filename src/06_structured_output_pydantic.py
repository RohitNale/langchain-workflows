from typing import Literal, Optional

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from utils.timer import timer

# Load environment variables from .env file
load_dotenv()


# Define a Pydantic model for structured output
class Review(BaseModel):
    key_themes: list[str] = Field(
        description="must write down all the important concept discussed in the review in a list"
    )
    summary: str = Field(description="must write down a breif summary of the review")
    sentiment: Literal["positive", "negative"] = Field(
        description="must written a sentiment of the riview, either Positive or Negative"
    )
    pros: Optional[list[str]] = Field(description="write down all the pros inside a list")
    cons: Optional[list[str]] = Field(description="write down all the cons inside a list")


@timer
def main():
    # Initialize Gemini model
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

    # Create a model with structured output using the Pydantic model
    structured_model = model.with_structured_output(Review, strict=True)

    # Define the prompt for the review
    prompt = """
    The new 'Aura 500' noise-canceling headphones have completely transformed my commute. The sound quality is simply outstanding; the bass is rich and the highs are crisp, making my music library feel brand new. Furthermore, the battery life is phenomenal, easily lasting 30 hours on a single charge—a massive advantage over my old pair. However, the design isn't flawless. They are noticeably heavier than competing models, which can cause some discomfort during long listening sessions. Also, the touch controls are overly sensitive, leading to accidental skips or pauses. Despite these minor drawbacks, the unparalleled audio fidelity and endurance make this a highly recommended purchase. The overall experience is definitely positive and a clear winner for audiophiles prioritizing sound performance.
    """
    # result = model.invoke(prompt)
    # print(result.content)
    # print("-" * 30)
    result = structured_model.invoke(prompt)
    for i in result:
        print(f"{i:<12}:", result[i])

if __name__ == "__main__":
    main()
