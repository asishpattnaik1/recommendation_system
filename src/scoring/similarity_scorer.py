"""Similarity scoring for parent-child relationships."""

import logging
import numpy as np
from typing import Dict, List, Tuple, Optional
import jellyfish
from geopy.distance import geodesic

from ..utils.config import settings

logger = logging.getLogger(__name__)


class SimilarityScorer:
    """Calculate similarity scores between companies."""
    
    def __init__(
        self,
        alpha: float = None,
        beta: float = None,
        gamma: float = None
    ):
        """Initialize similarity scorer.
        
        Args:
            alpha: Weight for cosine similarity (default from config)
            beta: Weight for geographic similarity (default from config)
            gamma: Weight for name matching (default from config)
        """
        self.alpha = alpha if alpha is not None else settings.alpha_cosine
        self.beta = beta if beta is not None else settings.beta_geo
        self.gamma = gamma if gamma is not None else settings.gamma_name
        
        # Validate weights sum to approximately 1
        total = self.alpha + self.beta + self.gamma
        if abs(total - 1.0) > 0.01:
            logger.warning(f"Weights don't sum to 1.0: α={self.alpha}, β={self.beta}, γ={self.gamma} (sum={total})")
        
        logger.info(f"Similarity Scorer initialized: α={self.alpha}, β={self.beta}, γ={self.gamma}")
    
    def cosine_similarity_from_distance(self, distance: float) -> float:
        """Convert cosine distance to similarity.
        
        Args:
            distance: Cosine distance (0 = identical, 2 = opposite)
            
        Returns:
            Cosine similarity (0 to 1)
        """
        # Cosine distance = 1 - cosine similarity
        # So cosine similarity = 1 - distance
        similarity = 1.0 - distance
        return max(0.0, min(1.0, similarity))  # Clamp to [0, 1]
    
    def geographic_similarity(
        self,
        lat1: float,
        lon1: float,
        lat2: float,
        lon2: float,
        scale: float = 500.0
    ) -> float:
        """Calculate geographic similarity score.
        
        Uses inverse distance with exponential decay.
        
        Args:
            lat1, lon1: First coordinate
            lat2, lon2: Second coordinate
            scale: Distance scale in km (default 500km)
            
        Returns:
            Geographic similarity (0 to 1)
        """
        try:
            distance_km = geodesic((lat1, lon1), (lat2, lon2)).kilometers
        except Exception as e:
            logger.warning(f"Error calculating distance: {e}")
            return 0.0
        
        # Inverse distance with normalization
        # Score = 1 at distance 0, approaches 0 at large distances
        similarity = 1.0 / (1.0 + distance_km / scale)
        
        return similarity
    
    def name_similarity(self, name1: str, name2: str) -> float:
        """Calculate name similarity using multiple methods.
        
        Combines:
        - Jaccard similarity on tokens
        - Jaro-Winkler distance (good for typos)
        - Longest common substring
        
        Args:
            name1: First company name
            name2: Second company name
            
        Returns:
            Name similarity (0 to 1)
        """
        name1_lower = name1.lower().strip()
        name2_lower = name2.lower().strip()
        
        # Exact match
        if name1_lower == name2_lower:
            return 1.0
        
        # Tokenize (split on spaces and punctuation)
        tokens1 = set(name1_lower.replace(',', ' ').replace('.', ' ').split())
        tokens2 = set(name2_lower.replace(',', ' ').replace('.', ' ').split())
        
        # Remove empty tokens
        tokens1 = {t for t in tokens1 if t}
        tokens2 = {t for t in tokens2 if t}
        
        if not tokens1 or not tokens2:
            return 0.0
        
        # Jaccard similarity
        intersection = len(tokens1 & tokens2)
        union = len(tokens1 | tokens2)
        jaccard = intersection / union if union > 0 else 0.0
        
        # Jaro-Winkler similarity (good for typos and variations)
        jaro_winkler = jellyfish.jaro_winkler_similarity(name1_lower, name2_lower)
        
        # Combine scores (weight Jaccard more heavily)
        combined = 0.7 * jaccard + 0.3 * jaro_winkler
        
        return combined
    
    def email_domain_similarity(self, domain1: str, domain2: str) -> float:
        """Calculate email domain similarity.
        
        Args:
            domain1: First email domain
            domain2: Second email domain
            
        Returns:
            Domain similarity (0 or 1, or 0.5 for subdomain match)
        """
        domain1_lower = domain1.lower().strip()
        domain2_lower = domain2.lower().strip()
        
        # Exact match
        if domain1_lower == domain2_lower:
            return 1.0
        
        # Check if one is a subdomain of the other
        # e.g., "uk.techcorp.com" and "techcorp.com"
        if domain1_lower in domain2_lower or domain2_lower in domain1_lower:
            return 0.8
        
        # Check if they share the main domain (second-level domain)
        # e.g., "mail.techcorp.com" and "info.techcorp.com"
        parts1 = domain1_lower.split('.')
        parts2 = domain2_lower.split('.')
        
        if len(parts1) >= 2 and len(parts2) >= 2:
            # Compare last two parts (domain.tld)
            if parts1[-2:] == parts2[-2:]:
                return 0.6
        
        return 0.0
    
    def suffix_match(self, suffix1: str, suffix2: str) -> float:
        """Calculate suffix match score.
        
        Args:
            suffix1: First company suffix
            suffix2: Second company suffix
            
        Returns:
            Match score (0 or 1)
        """
        return 1.0 if suffix1.lower() == suffix2.lower() else 0.0
    
    def prefix_match(self, prefix1: Optional[str], prefix2: Optional[str]) -> float:
        """Calculate prefix match score.
        
        Args:
            prefix1: First company prefix
            prefix2: Second company prefix
            
        Returns:
            Match score (0 or 1)
        """
        # Handle None and NaN values
        import pandas as pd
        
        p1 = ""
        p2 = ""
        
        if prefix1 and not (isinstance(prefix1, float) and pd.isna(prefix1)):
            p1 = str(prefix1).lower()
        
        if prefix2 and not (isinstance(prefix2, float) and pd.isna(prefix2)):
            p2 = str(prefix2).lower()
        
        return 1.0 if p1 == p2 else 0.0
    
    def calculate_name_match_score(
        self,
        child_name: str,
        parent_name: str,
        child_email: str,
        parent_email: str,
        child_suffix: str,
        parent_suffix: str,
        child_prefix: Optional[str] = None,
        parent_prefix: Optional[str] = None
    ) -> float:
        """Calculate composite name matching score.
        
        Combines multiple name-based signals.
        
        Args:
            child_name: Child company name
            parent_name: Parent company name
            child_email: Child email domain
            parent_email: Parent email domain
            child_suffix: Child company suffix
            parent_suffix: Parent company suffix
            child_prefix: Child company prefix
            parent_prefix: Parent company prefix
            
        Returns:
            Composite name match score (0 to 1)
        """
        # Individual scores
        name_sim = self.name_similarity(child_name, parent_name)
        email_sim = self.email_domain_similarity(child_email, parent_email)
        suffix_sim = self.suffix_match(child_suffix, parent_suffix)
        prefix_sim = self.prefix_match(child_prefix, parent_prefix)
        
        # Weighted combination
        # Name similarity is most important, then email, then suffix/prefix
        composite = (
            0.5 * name_sim +
            0.3 * email_sim +
            0.1 * suffix_sim +
            0.1 * prefix_sim
        )
        
        return composite
    
    def calculate_relationship_score(
        self,
        child_data: Dict,
        parent_data: Dict,
        vector_distance: float
    ) -> Dict:
        """Calculate complete relationship score.
        
        Args:
            child_data: Child company metadata
            parent_data: Parent company metadata
            vector_distance: Cosine distance from vector search
            
        Returns:
            Dictionary with scores and breakdown
        """
        # 1. Cosine similarity from vector distance
        cosine_sim = self.cosine_similarity_from_distance(vector_distance)
        
        # 2. Geographic similarity
        # Need to get lat/lon from full company data if available
        # For now, use a placeholder or load from CSV
        geo_sim = 0.5  # Will be enhanced when we have full data
        
        # 3. Name match score
        name_match = self.calculate_name_match_score(
            child_name=child_data['name'],
            parent_name=parent_data['name'],
            child_email=child_data['email_domain'],
            parent_email=parent_data['email_domain'],
            child_suffix=child_data['suffix'],
            parent_suffix=parent_data['suffix'],
            child_prefix=child_data.get('prefix'),
            parent_prefix=parent_data.get('prefix')
        )
        
        # 4. Calculate weighted final score
        final_score = (
            self.alpha * cosine_sim +
            self.beta * geo_sim +
            self.gamma * name_match
        )
        
        return {
            'final_score': final_score,
            'cosine_similarity': cosine_sim,
            'geo_similarity': geo_sim,
            'name_match': name_match,
            'breakdown': {
                'vector_component': self.alpha * cosine_sim,
                'geo_component': self.beta * geo_sim,
                'name_component': self.gamma * name_match
            }
        }
    
    def calculate_relationship_score_full(
        self,
        child_data: Dict,
        parent_data: Dict,
        vector_distance: float
    ) -> Dict:
        """Calculate complete relationship score with full company data.
        
        Args:
            child_data: Complete child company data (with lat/lon)
            parent_data: Complete parent company data (with lat/lon)
            vector_distance: Cosine distance from vector search
            
        Returns:
            Dictionary with scores and breakdown
        """
        # 1. Cosine similarity from vector distance
        cosine_sim = self.cosine_similarity_from_distance(vector_distance)
        
        # 2. Geographic similarity
        geo_sim = self.geographic_similarity(
            lat1=child_data['latitude'],
            lon1=child_data['longitude'],
            lat2=parent_data['latitude'],
            lon2=parent_data['longitude']
        )
        
        # 3. Name match score
        name_match = self.calculate_name_match_score(
            child_name=child_data['name'],
            parent_name=parent_data['name'],
            child_email=child_data['email_domain'],
            parent_email=parent_data['email_domain'],
            child_suffix=child_data['suffix'],
            parent_suffix=parent_data['suffix'],
            child_prefix=child_data.get('prefix'),
            parent_prefix=parent_data.get('prefix')
        )
        
        # 4. Calculate weighted final score
        final_score = (
            self.alpha * cosine_sim +
            self.beta * geo_sim +
            self.gamma * name_match
        )
        
        return {
            'final_score': final_score,
            'cosine_similarity': cosine_sim,
            'geo_similarity': geo_sim,
            'name_match': name_match,
            'breakdown': {
                'vector_component': self.alpha * cosine_sim,
                'geo_component': self.beta * geo_sim,
                'name_component': self.gamma * name_match
            }
        }
