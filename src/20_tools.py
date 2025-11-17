from langchain_community.tools import StructuredTool
from pydantic import BaseModel, Field

from utils.timer import timer


# Define the input schema for the multiplication function
class MultiplyInput(BaseModel):
    a: int = Field(description="The first number to multiply", required=True)
    b: int = Field(description="The second number to multiply", required=True)


# Define the multiplication function
def multiply_func(a: int, b: int) -> int:
    return a * b


@timer
def main():
    # Create a StructuredTool for the multiplication function
    multiply_tool = StructuredTool.from_function(
        func=multiply_func,
        name="multiply",
        description="Multiply two numbers",
        args_schema=MultiplyInput,
    )
    # Invoke the tool with sample inputs
    result = multiply_tool.invoke({"a": 5, "b": 4})
    print(result)  # Print the result


if __name__ == "__main__":
    main()
