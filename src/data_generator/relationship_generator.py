"""Generate parent-child relationships with ground truth labels."""

import random
from typing import List, Tuple
from .models import Company, Relationship
import logging
from geopy.distance import geodesic

logger = logging.getLogger(__name__)


class RelationshipGenerator:
    """Generate and validate parent-child relationships."""
    
    RELATIONSHIP_TYPES = {
        "subsidiary": {
            "confidence": 1.0,
            "weight": 0.4,
            "description": "Direct subsidiary of parent company"
        },
        "division": {
            "confidence": 0.95,
            "weight": 0.3,
            "description": "Business division or unit"
        },
        "branch": {
            "confidence": 0.9,
            "weight": 0.2,
            "description": "Regional branch office"
        },
        "regional_office": {
            "confidence": 0.85,
            "weight": 0.1,
            "description": "Regional or local office"
        }
    }
    
    def __init__(self):
        """Initialize relationship generator."""
        pass
    
    def calculate_similarity_score(self, child: Company, parent: Company) -> dict:
        """Calculate similarity metrics between child and parent."""
        
        # Name similarity (Jaccard on tokens)
        parent_tokens = set(parent.name.lower().split())
        child_tokens = set(child.name.lower().split())
        
        if parent_tokens and child_tokens:
            name_jaccard = len(parent_tokens & child_tokens) / len(parent_tokens | child_tokens)
        else:
            name_jaccard = 0.0
        
        # Email domain match
        email_match = 1.0 if parent.email_domain in child.email_domain or child.email_domain in parent.email_domain else 0.0
        
        # Geographic distance (in km)
        try:
            distance_km = geodesic(
                (parent.latitude, parent.longitude),
                (child.latitude, child.longitude)
            ).kilometers
        except:
            distance_km = 10000  # Default large distance on error
        
        # Geographic similarity (inverse distance, normalized)
        geo_similarity = 1.0 / (1.0 + distance_km / 500.0)  # 500km normalization
        
        # Country match
        country_match = 1.0 if parent.country == child.country else 0.0
        
        # Industry match
        industry_match = 1.0 if parent.industry == child.industry else 0.0
        
        # Suffix match
        suffix_match = 1.0 if parent.suffix == child.suffix else 0.0
        
        return {
            "name_similarity": name_jaccard,
            "email_match": email_match,
            "geo_similarity": geo_similarity,
            "distance_km": distance_km,
            "country_match": country_match,
            "industry_match": industry_match,
            "suffix_match": suffix_match
        }
    
    def determine_relationship_type(self, similarity: dict) -> Tuple[str, float]:
        """Determine relationship type based on similarity scores."""
        
        # Strong signals → subsidiary
        if similarity["email_match"] == 1.0 and similarity["name_similarity"] > 0.3:
            return "subsidiary", self.RELATIONSHIP_TYPES["subsidiary"]["confidence"]
        
        # Name + geographic proximity → branch
        if similarity["name_similarity"] > 0.4 and similarity["distance_km"] < 200:
            return "branch", self.RELATIONSHIP_TYPES["branch"]["confidence"]
        
        # Same country + industry → division
        if similarity["country_match"] == 1.0 and similarity["industry_match"] == 1.0:
            return "division", self.RELATIONSHIP_TYPES["division"]["confidence"]
        
        # Default to regional office
        return "regional_office", self.RELATIONSHIP_TYPES["regional_office"]["confidence"]
    
    def generate_relationship_reason(self, child: Company, parent: Company, similarity: dict) -> str:
        """Generate human-readable reason for the relationship."""
        reasons = []
        
        if similarity["name_similarity"] > 0.3:
            reasons.append(f"similar names ({similarity['name_similarity']:.2f} similarity)")
        
        if similarity["email_match"] == 1.0:
            reasons.append("shared email domain")
        
        if similarity["distance_km"] < 500:
            reasons.append(f"geographic proximity ({similarity['distance_km']:.0f}km)")
        
        if similarity["country_match"] == 1.0:
            reasons.append("same country")
        
        if similarity["industry_match"] == 1.0:
            reasons.append("same industry")
        
        if similarity["suffix_match"] == 1.0:
            reasons.append("same company suffix")
        
        if not reasons:
            reasons.append("organizational structure")
        
        return "; ".join(reasons)
    
    def create_relationship(self, child: Company, parent: Company) -> Relationship:
        """Create a relationship between child and parent companies."""
        
        # Calculate similarity
        similarity = self.calculate_similarity_score(child, parent)
        
        # Determine relationship type
        rel_type, confidence = self.determine_relationship_type(similarity)
        
        # Generate reason
        reason = self.generate_relationship_reason(child, parent, similarity)
        
        return Relationship(
            child_id=child.id,
            parent_id=parent.id,
            relationship_type=rel_type,
            confidence=confidence,
            reason=reason
        )
    
    def generate_relationships(
        self, 
        companies: List[Company]
    ) -> List[Relationship]:
        """Generate all relationships from companies list."""
        relationships = []
        
        # Extract parents and children
        parents = [c for c in companies if c.company_type == "parent"]
        children = [c for c in companies if c.company_type == "child"]
        
        logger.info(f"Generating relationships for {len(children)} children and {len(parents)} parents")
        
        # For each child, find its parent (based on ID pattern or create relationship)
        for child in children:
            # Extract parent ID from child ID pattern (e.g., CHILD_PARENT_0001_01 → PARENT_0001)
            if child.id.startswith("CHILD_PARENT_"):
                parent_id = child.id.split("_")[1] + "_" + child.id.split("_")[2]
                parent = next((p for p in parents if p.id == parent_id), None)
                
                if parent:
                    relationship = self.create_relationship(child, parent)
                    relationships.append(relationship)
                else:
                    logger.warning(f"Parent {parent_id} not found for child {child.id}")
        
        logger.info(f"Generated {len(relationships)} relationships")
        return relationships
