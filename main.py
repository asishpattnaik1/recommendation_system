"""Main entry point for the recommendation system."""

import logging
from pathlib import Path

from src.utils.config import settings


def setup_logging():
    """Configure logging for the application."""
    log_path = Path(settings.log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    
    logging.basicConfig(
        level=getattr(logging, settings.log_level),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(settings.log_file),
            logging.StreamHandler()
        ]
    )


def main():
    """Main function to run the recommendation system."""
    setup_logging()
    logger = logging.getLogger(__name__)
    
    logger.info("=" * 60)
    logger.info("Parent-Child Company Relationship Recommendation System")
    logger.info("=" * 60)
    logger.info(f"Vector DB: {settings.vector_db_type}")
    logger.info(f"Embedding Model: {settings.embedding_model}")
    logger.info(f"API Port: {settings.api_port}")
    logger.info("=" * 60)
    
    print("\n✅ Project structure initialized successfully!")
    print("\nNext steps:")
    print("1. Install dependencies: pip install -r requirements.txt")
    print("2. Generate synthetic data: python -m src.data_generator.synthetic_company_data")
    print("3. Run API server: uvicorn src.api.main:app --reload")
    print("\nFor more information, see README.md")


if __name__ == "__main__":
    main()
