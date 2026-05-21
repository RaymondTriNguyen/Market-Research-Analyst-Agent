import os
import sys
from crewai import Agent, Task, Crew, LLM
from dotenv import load_dotenv
from litellm import completion
from crewai_tools import (
    DirectoryReadTool,
    FileReadTool,
    SerperDevTool,
    WebsiteSearchTool,
)

load_dotenv()

OPENAI_MODEL = "gpt-4o-mini"


def _require_env(name: str) -> str:
    value = (os.getenv(name) or "").strip()
    if not value:
        print(f"Error: {name} is missing from .env", file=sys.stderr)
        sys.exit(1)
    os.environ[name] = value
    return value


def _validate_openai_key(api_key: str) -> None:
    try:
        completion(
            model=OPENAI_MODEL,
            messages=[{"role": "user", "content": "ping"}],
            api_key=api_key,
            max_tokens=1,
        )
    except Exception as e:
        if "invalid_api_key" in str(e).lower() or "401" in str(e) or "incorrect api key" in str(e).lower():
            print(
                "Error: OPENAI_API_KEY is invalid or expired.\n"
                "Create a new key at https://platform.openai.com/api-keys and update .env",
                file=sys.stderr,
            )
            sys.exit(1)
        raise


openai_key = _require_env("OPENAI_API_KEY")
_require_env("SERPER_API_KEY")
_validate_openai_key(openai_key)

llm = LLM(model=OPENAI_MODEL, api_key=openai_key)

docs_tool = DirectoryReadTool(directory="./blog-posts")
file_tool = FileReadTool()
search_tool = SerperDevTool()
# Fresh collection avoids conflict with earlier sentence-transformer runs in ChromaDB
web_rag_tool = WebsiteSearchTool(collection_name="research_website_openai")

os.makedirs("blog-posts", exist_ok=True)

researcher = Agent(
    role="Market Research Analyst",
    goal="Provide up-to-date market analysis of the AI industry",
    backstory="An expert analyst with a keen eye for market trends.",
    llm=llm,
    tools=[search_tool, web_rag_tool],
    verbose=True,
)

writer = Agent(
    role="Content Writer",
    goal="Craft engaging blog posts about the AI industry",
    backstory="A skilled writer with a passion for technology.",
    llm=llm,
    tools=[docs_tool, file_tool],
    verbose=True,
)

research = Task(
    description="Research the latest trends in the AI industry and provide a summary.",
    expected_output="A summary of the top 3 trending developments in the AI industry with a unique perspective on their significance.",
    agent=researcher,
)

write = Task(
    description="Write an engaging blog post about the AI industry, based on the research analyst's summary. Draw inspiration from the latest blog posts in the directory.",
    expected_output="A 4-paragraph blog post formatted in markdown with engaging, informative, and accessible content, avoiding complex jargon.",
    agent=writer,
    output_file="blog-posts/new_post.md",
)

crew = Crew(
    agents=[researcher, writer],
    tasks=[research, write],
    verbose=True,
    planning=True,
    planning_llm=llm,
)

if __name__ == "__main__":
    result = crew.kickoff()
    print(result)
