from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI

from utils.timer import timer

# Load environment variables from .env file
load_dotenv()


@timer
def main():
    # Initialize Gemini model
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    # Create a chat prompt template with a system message, chat history placeholder, and human query
    chat_template = ChatPromptTemplate(
        [
            ("system", "You are a helpful customer support agent."),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{query}"),
        ]
    )
    # --- 1. Load Existing History ---
    chat_history = []
    HISTORY_FILE = "chatbot_history.txt"
    with open(HISTORY_FILE, "a+") as file:
        file.seek(0)
        chat_history.extend(file.readlines())

    # --- 2. Invoke Model ---
    user_query = "How to find the order?"
    prompt = chat_template.invoke({"chat_history": chat_history, "query": user_query})
    # print(prompt)
    result = model.invoke(prompt)
    print("AI Response:", result.content)

    # Format the new entries for saving
    human_entry = f"Human: {user_query}\n"
    ai_entry = f"AI: {result.content}\n"

    # Open the file in append mode ('a') and write the new lines
    with open(HISTORY_FILE, "a") as file:
        file.write(human_entry)
        file.write(ai_entry)

    print("-" * 30)
    print(f"✅ Successfully appended query and response to {HISTORY_FILE}")


if __name__ == "__main__":
    main()
