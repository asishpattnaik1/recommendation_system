"""Categorical feature encoding."""

import logging
import numpy as np
from typing import List, Dict, Optional
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

logger = logging.getLogger(__name__)


class CategoricalEncoder:
    """Encode categorical features (suffixes, prefixes, countries)."""
    
    # Common company suffixes
    SUFFIXES = [
        "Inc", "Ltd", "LLC", "Corp", "Corporation", "Company", "Co",
        "Plc", "GmbH", "SA", "AG", "Group", "Holdings", "Enterprises",
        "Industries", "Systems", "Solutions", "Technologies", "Services"
    ]
    
    # Common company prefixes
    PREFIXES = [
        None, "The", "Global", "International", "United", "National",
        "New", "Advanced", "Premier", "Elite", "Royal"
    ]
    
    def __init__(self):
        """Initialize categorical encoder."""
        self.suffix_encoder = None
        self.prefix_encoder = None
        self.country_encoder = None
        self.industry_encoder = None
        
        self.suffix_mapping = {suffix: idx for idx, suffix in enumerate(self.SUFFIXES)}
        self.prefix_mapping = {prefix: idx for idx, prefix in enumerate(self.PREFIXES)}
    
    def encode_suffix(self, suffix: str) -> np.ndarray:
        """Encode company suffix as one-hot vector.
        
        Args:
            suffix: Company suffix (e.g., "Inc", "Ltd")
            
        Returns:
            One-hot encoded vector
        """
        # Get index or use last index for unknown
        idx = self.suffix_mapping.get(suffix, len(self.SUFFIXES) - 1)
        
        # Create one-hot vector
        vector = np.zeros(len(self.SUFFIXES))
        vector[idx] = 1.0
        
        return vector
    
    def encode_prefix(self, prefix: Optional[str]) -> np.ndarray:
        """Encode company prefix as one-hot vector.
        
        Args:
            prefix: Company prefix (e.g., "Global", None)
            
        Returns:
            One-hot encoded vector
        """
        # Get index or use first index (None) for unknown
        idx = self.prefix_mapping.get(prefix, 0)
        
        # Create one-hot vector
        vector = np.zeros(len(self.PREFIXES))
        vector[idx] = 1.0
        
        return vector
    
    def encode_country(self, country: str, country_list: List[str]) -> np.ndarray:
        """Encode country using simple index encoding.
        
        Args:
            country: Country name
            country_list: List of all unique countries
            
        Returns:
            Normalized index vector
        """
        try:
            idx = country_list.index(country)
            # Normalize to [0, 1]
            return np.array([idx / len(country_list)])
        except ValueError:
            return np.array([0.0])
    
    def encode_industry(self, industry: Optional[str], industry_list: List[str]) -> np.ndarray:
        """Encode industry using simple index encoding.
        
        Args:
            industry: Industry name
            industry_list: List of all unique industries
            
        Returns:
            Normalized index vector
        """
        if industry is None:
            return np.array([0.0])
        
        try:
            idx = industry_list.index(industry)
            # Normalize to [0, 1]
            return np.array([idx / len(industry_list)])
        except ValueError:
            return np.array([0.0])
    
    def encode_company_categorical(
        self,
        suffix: str,
        prefix: Optional[str],
        country: str,
        industry: Optional[str],
        country_list: List[str],
        industry_list: List[str]
    ) -> np.ndarray:
        """Encode all categorical features for a company.
        
        Args:
            suffix: Company suffix
            prefix: Company prefix
            country: Country name
            industry: Industry sector
            country_list: List of unique countries
            industry_list: List of unique industries
            
        Returns:
            Concatenated categorical feature vector
        """
        suffix_vec = self.encode_suffix(suffix)
        prefix_vec = self.encode_prefix(prefix)
        country_vec = self.encode_country(country, country_list)
        industry_vec = self.encode_industry(industry, industry_list)
        
        # Concatenate all categorical features
        return np.concatenate([suffix_vec, prefix_vec, country_vec, industry_vec])
    
    def batch_encode_categorical(
        self,
        companies: List[Dict],
        country_list: List[str] = None,
        industry_list: List[str] = None
    ) -> np.ndarray:
        """Encode categorical features for multiple companies.
        
        Args:
            companies: List of company dictionaries
            country_list: List of unique countries (auto-extracted if None)
            industry_list: List of unique industries (auto-extracted if None)
            
        Returns:
            Numpy array of shape (n_companies, n_categorical_features)
        """
        # Extract unique countries and industries if not provided
        if country_list is None:
            country_list = sorted(list(set(c['country'] for c in companies)))
        
        if industry_list is None:
            industries = [c.get('industry') for c in companies if c.get('industry')]
            industry_list = sorted(list(set(industries)))
        
        logger.info(f"Encoding categorical features: {len(country_list)} countries, {len(industry_list)} industries")
        
        # Encode each company
        features = np.array([
            self.encode_company_categorical(
                suffix=comp['suffix'],
                prefix=comp.get('prefix'),
                country=comp['country'],
                industry=comp.get('industry'),
                country_list=country_list,
                industry_list=industry_list
            )
            for comp in companies
        ])
        
        logger.info(f"Encoded categorical features: {features.shape}")
        return features, country_list, industry_list
