"""Check installed runtime dependencies without contacting external services."""

from importlib.metadata import version

if __name__ == "__main__":
    for package in ["fastapi", "langchain-openai", "langchain-text-splitters", "pinecone", "pypdf"]:
        print(f"{package}=={version(package)}")
