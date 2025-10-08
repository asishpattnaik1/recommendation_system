"""Text embedding generation using Sentence-BERT."""

import logging
from typing import List, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
from pathlib import Path

from ..utils.config import settings

logger = logging.getLogger(__name__)


class TextEmbedder:
    """Generate text embeddings using Sentence-BERT models."""
    
    def __init__(
        self, 
        model_name: str = None,
        cache_dir: str = None
    ):
        """Initialize text embedder.
        
        Args:
            model_name: Name of the sentence-transformers model
            cache_dir: Directory to cache downloaded models
        """
        self.model_name = model_name or settings.embedding_model
        self.cache_dir = cache_dir or "models/embeddings"
        
        # Ensure cache directory exists
        Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Loading embedding model: {self.model_name}")
        self.model = SentenceTransformer(
            self.model_name,
            cache_folder=self.cache_dir
        )
        
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        logger.info(f"Model loaded. Embedding dimension: {self.embedding_dim}")
    
    def create_company_text(
        self,
        name: str,
        prefix: Optional[str],
        suffix: str,
        address: str,
        city: str,
        state: str,
        country: str,
        email_domain: str,
        industry: Optional[str] = None
    ) -> str:
        """Create composite text representation of a company.
        
        Args:
            name: Company name
            prefix: Company prefix (e.g., "Global")
            suffix: Company suffix (e.g., "Inc")
            address: Street address
            city: City name
            state: State/province
            country: Country name
            email_domain: Email domain
            industry: Industry sector
            
        Returns:
            Formatted text string for embedding
        """
        # Build name with prefix/suffix
        if prefix:
            full_name = f"{prefix} {name} {suffix}"
        else:
            full_name = f"{name} {suffix}"
        
        # Build location
        location = f"{city}, {state}, {country}"
        
        # Create composite text with separators
        parts = [
            full_name,
            location,
            email_domain
        ]
        
        if industry:
            parts.append(industry)
        
        # Join with pipe separator for clear segmentation
        return " | ".join(parts)
    
    def embed_text(self, text: str) -> np.ndarray:
        """Generate embedding for a single text.
        
        Args:
            text: Input text string
            
        Returns:
            Numpy array of embeddings
        """
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding
    
    def embed_texts(
        self, 
        texts: List[str],
        batch_size: int = 32,
        show_progress: bool = True
    ) -> np.ndarray:
        """Generate embeddings for multiple texts.
        
        Args:
            texts: List of input texts
            batch_size: Batch size for encoding
            show_progress: Show progress bar
            
        Returns:
            Numpy array of shape (n_texts, embedding_dim)
        """
        logger.info(f"Embedding {len(texts)} texts...")
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True
        )
        logger.info(f"Generated embeddings: {embeddings.shape}")
        return embeddings
    
    def embed_company(self, company_data: dict) -> np.ndarray:
        """Generate embedding for a company record.
        
        Args:
            company_data: Dictionary with company fields
            
        Returns:
            Numpy array embedding
        """
        text = self.create_company_text(
            name=company_data['name'],
            prefix=company_data.get('prefix'),
            suffix=company_data['suffix'],
            address=company_data['street_address'],
            city=company_data['city'],
            state=company_data['state'],
            country=company_data['country'],
            email_domain=company_data['email_domain'],
            industry=company_data.get('industry')
        )
        
        return self.embed_text(text)
    
    def embed_companies_batch(
        self, 
        companies: List[dict],
        batch_size: int = 32,
        show_progress: bool = True
    ) -> np.ndarray:
        """Generate embeddings for multiple companies.
        
        Args:
            companies: List of company dictionaries
            batch_size: Batch size for encoding
            show_progress: Show progress bar
            
        Returns:
            Numpy array of shape (n_companies, embedding_dim)
        """
        # Create text representations
        texts = [
            self.create_company_text(
                name=comp['name'],
                prefix=comp.get('prefix'),
                suffix=comp['suffix'],
                address=comp['street_address'],
                city=comp['city'],
                state=comp['state'],
                country=comp['country'],
                email_domain=comp['email_domain'],
                industry=comp.get('industry')
            )
            for comp in companies
        ]
        
        return self.embed_texts(texts, batch_size, show_progress)
