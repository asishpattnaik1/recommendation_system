"""Configuration management for the recommendation system."""

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Vector Database Configuration
    vector_db_type: str = Field(default="chromadb", alias="VECTOR_DB_TYPE")
    vector_db_path: str = Field(default="./data/vector_db", alias="VECTOR_DB_PATH")
    collection_name: str = Field(default="companies", alias="COLLECTION_NAME")
    
    # Model Configuration
    embedding_model: str = Field(default="all-MiniLM-L6-v2", alias="EMBEDDING_MODEL")
    embedding_dimension: int = Field(default=384, alias="EMBEDDING_DIMENSION")
    
    # Scoring Weights
    alpha_cosine: float = Field(default=0.5, alias="ALPHA_COSINE")
    beta_geo: float = Field(default=0.3, alias="BETA_GEO")
    gamma_name: float = Field(default=0.2, alias="GAMMA_NAME")
    
    # Synthetic Data Generation
    num_parent_companies: int = Field(default=200, alias="NUM_PARENT_COMPANIES")
    num_child_companies: int = Field(default=800, alias="NUM_CHILD_COMPANIES")
    num_noise_companies: int = Field(default=200, alias="NUM_NOISE_COMPANIES")
    
    # API Configuration
    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    api_reload: bool = Field(default=True, alias="API_RELOAD")
    
    # Logging
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    log_file: str = Field(default="./logs/app.log", alias="LOG_FILE")
    
    # Evaluation
    test_split_ratio: float = Field(default=0.15, alias="TEST_SPLIT_RATIO")
    validation_split_ratio: float = Field(default=0.15, alias="VALIDATION_SPLIT_RATIO")
    
    class Config:
        env_file = ".env"
        case_sensitive = False


# Global settings instance
settings = Settings()
