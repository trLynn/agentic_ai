from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    OPENAI_API_KEY: str
    TAVILY_API_KEY: str
    LANGCHAIN_TRACING_V2: str = "true"
    LANGCHAIN_API_KEY: str | None = None

    class Config:
        env_file = ".env"

settings = Settings()