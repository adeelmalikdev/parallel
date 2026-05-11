from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

# Load variables from .env
load_dotenv()

# 1. SETUP
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
parser = StrOutputParser()

# ==========================================
# PART 1: PRODUCT ANALYZER (PARALLEL)
# ==========================================
print("--- PART 1: PARALLEL ANALYZER ---")
tagline_chain = PromptTemplate.from_template("Write a 3-word catchy tagline for: {product}") | llm | parser
audience_chain = PromptTemplate.from_template("Who is the target audience for: {product}? (1 sentence)") | llm | parser
channel_chain = PromptTemplate.from_template("Best social media platform for: {product}? (1 word)") | llm | parser

parallel_analyzer = (
    {"product": RunnablePassthrough()} 
    | RunnableParallel(tagline=tagline_chain, audience=audience_chain, channel=channel_chain)
)

results = parallel_analyzer.invoke("Smart Coffee Mug that stays at 135 degrees")
print(f"Tagline: {results['tagline']}\nAudience: {results['audience']}\nChannel: {results['channel']}")
print("\n" + "="*30 + "\n")

# ==========================================
# PART 2: STORY STUDIO (SEQUENTIAL ASSIGNMENT)
# ==========================================
print("--- PART 2: STORY STUDIO ---")
# Pattern: Each step adds a new key to the dictionary for the next step to use
char_chain = ChatPromptTemplate.from_template("Create a character profile for the theme: {theme}") | llm | parser
story_chain = ChatPromptTemplate.from_template("Write a 3-sentence story about: {character}") | llm | parser
title_chain = ChatPromptTemplate.from_template("Give this story a title: {story}") | llm | parser

story_pipeline = (
    {"theme": RunnablePassthrough()}
    | RunnablePassthrough.assign(character=char_chain)
    | RunnablePassthrough.assign(story=story_chain)
    | RunnablePassthrough.assign(title=title_chain)
)

final_output = story_pipeline.invoke("A cyberpunk detective")

print("--- Final Story Package ---")
print(f"TITLE: {final_output['title']}")
print(f"\nCHARACTER:\n{final_output['character']}")
print(f"\nSTORY:\n{final_output['story']}")