from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from utils.timer import timer

# Load environment variables from .env file
load_dotenv()


@timer
def main():
    # Initialize Gemini model
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

    # Start chat history with a system message
    chat_history = [SystemMessage(content="Yout are a helpful AI Assistant")]

    # Main chat loop
    while True:
        user_input = input("You:")
        chat_history.append(HumanMessage(content=user_input))
        if user_input.lower() == "exit":
            break
        # Get model response for the chat history
        result = model.invoke(chat_history)
        chat_history.append(AIMessage(content=result.content))
        print("Bot:", result.content)

    # Print the chat history at the end
    print("Chat history:")
    for i in chat_history:
        print(i)


if __name__ == "__main__":
    main()
