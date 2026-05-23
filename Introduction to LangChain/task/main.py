# Write your solution below
# install the required packages:
# pip install langchain-core python-dotenv langchain-openai
import os

import dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

dotenv.load_dotenv()

COLLECTION_NAME = "planet_collection"

PLANET_DISTANCE_FROM_SUN = {"earth": 1, "mars": 1.5, "jupiter": 5.2, "pluto": 39.5}
PLANET_PERIODS_IN_EARTH_YEARS = {"earth": 1, "mars": 1.88, "jupiter": 11.86, "pluto": 248}


def load_data_to_db():
    """
    Loads planet data into a Chroma database for retrieval and querying.
    """
    global db
    embeddings = OpenAIEmbeddings(
        base_url=os.getenv("OPENAI_API_BASE"),
        model="text-embedding-3-small"
    )
    loader = DirectoryLoader("planets", glob="*.txt", loader_cls=TextLoader)
    documents = loader.load()

    text_splitter = CharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=50,
        chunk_overlap=0,
    )
    split_documents = text_splitter.split_documents(documents)

    db = Chroma.from_documents(split_documents, embeddings)

@tool("PlanetDistanceSun")
def planet_distance_sun(planet: str) -> str:
    """
    Retrieves the distance of a planet from the Sun in Astronomical Units (AU).

    Args:
        planet (str): The name of the planet.

    Returns:
        str: The distance of the planet from the Sun in AU, or a message if data is not available.
    """
    value = PLANET_DISTANCE_FROM_SUN.get(planet.lower())
    if value is not None:
        return f"{planet.capitalize()} is approximately {value} AU from the Sun."
    return f"Information about the distance of {planet.capitalize()} from the Sun is not available in this tool."


@tool("PlanetRevolutionPeriod")
def planet_revolution_period(planet: str) -> str:
    """
    Retrieves the revolution period of a planet around the Sun.

    Args:
        planet (str): The name of the planet.

    Returns:
        str: The revolution period of the planet in Earth years, or a message if data is not available.
    """
    value = PLANET_PERIODS_IN_EARTH_YEARS.get(planet.lower())
    if value is not None:
        return f"{planet.capitalize()} takes approximately {value} Earth {'years' if value != 1 else 'year'} to revolve around the Sun."
    return f"Information about the revolution period of {planet.capitalize()} is not available in this tool."

@tool("PlanetGeneralInfo")
def planet_general_info(planet: str) -> str:
    """
    Retrieves general information about a planet when the user queries not about distance or revolution period.

    Args:
        planet (str): The name of the planet.

    Returns:
        str: General information about the planet, or a message if data is not available.
    """
    docs = db.similarity_search(planet, k=1)
    if len(docs) == 0:
        return f"Additional information for {planet.capitalize()} is not available in this tool."
    return f"{docs[0].page_content}"

def process_chat_response(response):
    """
    Processes the chat response from the LLM, handling tool calls if present.

    Args:
        response (LLMResult): The response from the LLM.

    Returns:
        str: The final response content after processing tool calls.
    """
    if response.tool_calls:
        for tool_call in response.tool_calls:
            fn_name = tool_call.get('name')
            matched_fn = next((fn for fn in tool_list if fn.name == fn_name), None)
            result = matched_fn.invoke(tool_call.get('args'))
            if result is None:
                print(f"Failed to retrieve information")
            else:
                print(result)
    if response.content:
        print(response.content)
    return response.content

def process_with_llm_chain(question: str):
    """
    Processes a user's question using an LLM chain with tool calls.

    Args:
        question (str): The user's question to be processed.

    Returns:
        None
    """
    prompt = ChatPromptTemplate.from_template("Tell me about {question}")
    llm = ChatOpenAI(
        base_url=os.getenv("OPENAI_API_BASE"),
        temperature=0,
        model="gpt-4-turbo",
    )
    model_with_tools = llm.bind_tools(tools=tool_list)
    chain = prompt | model_with_tools | RunnableLambda(process_chat_response)
    chain.invoke({"question" : question})
    print(chain)

tool_list = [planet_distance_sun, planet_revolution_period, planet_general_info]

if __name__ == "__main__":
    load_data_to_db()
    process_with_llm_chain(input())
