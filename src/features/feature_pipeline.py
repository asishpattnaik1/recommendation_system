"""Complete feature engineering pipeline."""

import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm

from .text_embedder import TextEmbedder
from .geo_processor import GeoProcessor
from .categorical_encoder import CategoricalEncoder
from ..utils.config import settings

logger = logging.getLogger(__name__)


class FeaturePipeline:
    """Complete feature engineering pipeline for company data."""
    
    def __init__(
        self,
        embedding_model: str = None,
        cache_dir: str = None
    ):
        """Initialize feature pipeline.
        
        Args:
            embedding_model: Name of sentence-transformers model
            cache_dir: Directory to cache models
        """
        logger.info("Initializing Feature Pipeline...")
        
        self.text_embedder = TextEmbedder(
            model_name=embedding_model,
            cache_dir=cache_dir
        )
        self.geo_processor = GeoProcessor()
        self.categorical_encoder = CategoricalEncoder()
        
        # Store dimensions
        self.text_dim = self.text_embedder.embedding_dim
        self.geo_dim = 4  # [norm_lat, norm_lon, sin_lat, cos_lon]
        self.categorical_dim = None  # Will be determined during encoding
        self.total_dim = None
        
        logger.info("Feature Pipeline initialized!")
    
    def process_company(
        self,
        company: Dict,
        country_list: List[str],
        industry_list: List[str]
    ) -> np.ndarray:
        """Process a single company into feature vector.
        
        Args:
            company: Company dictionary
            country_list: List of unique countries
            industry_list: List of unique industries
            
        Returns:
            Combined feature vector
        """
        # 1. Text embedding
        text_features = self.text_embedder.embed_company(company)
        
        # 2. Geo features
        geo_features = self.geo_processor.create_geo_features(
            company['latitude'],
            company['longitude']
        )
        
        # 3. Categorical features
        categorical_features = self.categorical_encoder.encode_company_categorical(
            suffix=company['suffix'],
            prefix=company.get('prefix'),
            country=company['country'],
            industry=company.get('industry'),
            country_list=country_list,
            industry_list=industry_list
        )
        
        # Concatenate all features
        combined = np.concatenate([text_features, geo_features, categorical_features])
        
        return combined
    
    def process_companies(
        self,
        companies: List[Dict],
        batch_size: int = 32,
        show_progress: bool = True
    ) -> Tuple[np.ndarray, Dict]:
        """Process multiple companies into feature matrix.
        
        Args:
            companies: List of company dictionaries
            batch_size: Batch size for text embedding
            show_progress: Show progress bars
            
        Returns:
            Tuple of (feature_matrix, metadata)
        """
        logger.info(f"Processing {len(companies)} companies...")
        
        # Extract unique values for categorical encoding
        country_list = sorted(list(set(c['country'] for c in companies)))
        industries = [c.get('industry') for c in companies if c.get('industry')]
        industry_list = sorted(list(set(industries)))
        
        logger.info(f"Found {len(country_list)} countries, {len(industry_list)} industries")
        
        # 1. Generate text embeddings (batch)
        logger.info("Step 1/3: Generating text embeddings...")
        text_features = self.text_embedder.embed_companies_batch(
            companies,
            batch_size=batch_size,
            show_progress=show_progress
        )
        
        # 2. Generate geo features (batch)
        logger.info("Step 2/3: Generating geospatial features...")
        coordinates = [(c['latitude'], c['longitude']) for c in companies]
        geo_features = self.geo_processor.batch_create_geo_features(coordinates)
        
        # 3. Generate categorical features (batch)
        logger.info("Step 3/3: Encoding categorical features...")
        categorical_features, _, _ = self.categorical_encoder.batch_encode_categorical(
            companies,
            country_list=country_list,
            industry_list=industry_list
        )
        
        # Concatenate all features
        logger.info("Combining all features...")
        feature_matrix = np.concatenate(
            [text_features, geo_features, categorical_features],
            axis=1
        )
        
        # Update dimensions
        self.categorical_dim = categorical_features.shape[1]
        self.total_dim = feature_matrix.shape[1]
        
        # Create metadata
        metadata = {
            "num_companies": len(companies),
            "text_dim": self.text_dim,
            "geo_dim": self.geo_dim,
            "categorical_dim": self.categorical_dim,
            "total_dim": self.total_dim,
            "embedding_model": self.text_embedder.model_name,
            "country_list": country_list,
            "industry_list": industry_list
        }
        
        logger.info(f"✅ Feature matrix created: {feature_matrix.shape}")
        logger.info(f"   - Text features: {self.text_dim}d")
        logger.info(f"   - Geo features: {self.geo_dim}d")
        logger.info(f"   - Categorical features: {self.categorical_dim}d")
        logger.info(f"   - Total: {self.total_dim}d")
        
        return feature_matrix, metadata
    
    def process_from_csv(
        self,
        csv_path: str,
        output_path: str = None,
        batch_size: int = 32
    ) -> Tuple[np.ndarray, pd.DataFrame, Dict]:
        """Process companies from CSV file.
        
        Args:
            csv_path: Path to companies CSV
            output_path: Path to save processed features (optional)
            batch_size: Batch size for processing
            
        Returns:
            Tuple of (feature_matrix, companies_df, metadata)
        """
        logger.info(f"Loading companies from: {csv_path}")
        companies_df = pd.read_csv(csv_path)
        
        # Convert to list of dicts
        companies = companies_df.to_dict('records')
        
        # Process companies
        feature_matrix, metadata = self.process_companies(
            companies,
            batch_size=batch_size,
            show_progress=True
        )
        
        # Save if output path provided
        if output_path:
            output_dir = Path(output_path).parent
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Save feature matrix
            np.save(output_path, feature_matrix)
            logger.info(f"💾 Saved features to: {output_path}")
            
            # Save metadata
            metadata_path = output_dir / "feature_metadata.json"
            import json
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            logger.info(f"💾 Saved metadata to: {metadata_path}")
        
        return feature_matrix, companies_df, metadata


def main():
    """Main execution function for feature engineering."""
    logger.info("=" * 60)
    logger.info("Starting Feature Engineering Pipeline")
    logger.info("=" * 60)
    
    # Initialize pipeline
    pipeline = FeaturePipeline(
        embedding_model=settings.embedding_model,
        cache_dir="models/embeddings"
    )
    
    # Process companies
    input_path = "data/raw/companies.csv"
    output_path = "data/processed/company_features.npy"
    
    feature_matrix, companies_df, metadata = pipeline.process_from_csv(
        csv_path=input_path,
        output_path=output_path,
        batch_size=32
    )
    
    logger.info("\n" + "=" * 60)
    logger.info("✅ Feature Engineering Complete!")
    logger.info("=" * 60)
    logger.info(f"Feature matrix: {feature_matrix.shape}")
    logger.info(f"Saved to: {output_path}")
    logger.info("\nNext steps:")
    logger.info("1. Set up vector database (ChromaDB)")
    logger.info("2. Load features into vector store")
    logger.info("3. Implement similarity search")
    logger.info("=" * 60)
    
    return feature_matrix, companies_df, metadata


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    main()
