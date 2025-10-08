"""Main recommendation engine that combines vector search and scoring."""

import logging
import pandas as pd
from typing import List, Dict, Optional, Tuple
from pathlib import Path

from ..database.vector_store import VectorStore
from ..scoring.similarity_scorer import SimilarityScorer
from ..utils.config import settings

logger = logging.getLogger(__name__)


class RecommendationEngine:
    """Main recommendation engine for finding parent-child relationships."""
    
    def __init__(
        self,
        vector_store: VectorStore = None,
        scorer: SimilarityScorer = None,
        companies_df: pd.DataFrame = None
    ):
        """Initialize recommendation engine.
        
        Args:
            vector_store: Vector store instance (will create if None)
            scorer: Similarity scorer instance (will create if None)
            companies_df: DataFrame with company data (will load if None)
        """
        logger.info("Initializing Recommendation Engine...")
        
        # Initialize vector store
        if vector_store is None:
            self.vector_store = VectorStore()
            self.vector_store.get_collection()
        else:
            self.vector_store = vector_store
        
        # Initialize scorer
        self.scorer = scorer if scorer is not None else SimilarityScorer()
        
        # Load companies data
        if companies_df is None:
            logger.info("Loading companies data...")
            self.companies_df = pd.read_csv("data/raw/companies.csv")
        else:
            self.companies_df = companies_df
        
        # Create lookup dictionary for fast access
        self.companies_dict = self.companies_df.set_index('id').to_dict('index')
        
        logger.info(f"✅ Recommendation Engine ready! ({len(self.companies_df)} companies loaded)")
    
    def get_company_data(self, company_id: str) -> Dict:
        """Get full company data by ID.
        
        Args:
            company_id: Company ID
            
        Returns:
            Dictionary with company data
        """
        if company_id not in self.companies_dict:
            raise ValueError(f"Company {company_id} not found")
        
        return self.companies_dict[company_id]
    
    def find_parent_candidates(
        self,
        child_id: str,
        n_candidates: int = 10,
        filter_type: str = "parent"
    ) -> List[Dict]:
        """Find parent company candidates for a child company.
        
        Args:
            child_id: Child company ID
            n_candidates: Number of candidates to retrieve from vector search
            filter_type: Filter by company type (parent, child, noise, or None)
            
        Returns:
            List of candidate dictionaries with scores
        """
        logger.info(f"Finding parent candidates for: {child_id}")
        
        # Get child company data
        child_data = self.get_company_data(child_id)
        
        # Perform vector search
        where_filter = {"company_type": filter_type} if filter_type else None
        
        search_results = self.vector_store.search_by_id(
            company_id=child_id,
            n_results=n_candidates,
            where=where_filter
        )
        
        # Score each candidate
        candidates = []
        
        for parent_id, distance, metadata in zip(
            search_results['ids'],
            search_results['distances'],
            search_results['metadatas']
        ):
            # Get full parent data
            parent_data = self.get_company_data(parent_id)
            
            # Calculate relationship score
            scores = self.scorer.calculate_relationship_score_full(
                child_data=child_data,
                parent_data=parent_data,
                vector_distance=distance
            )
            
            # Build candidate result
            candidate = {
                'parent_id': parent_id,
                'parent_name': parent_data['name'],
                'parent_type': parent_data['company_type'],
                'parent_country': parent_data['country'],
                'parent_city': parent_data['city'],
                'parent_email_domain': parent_data['email_domain'],
                'scores': scores,
                'final_score': scores['final_score'],
                'vector_distance': distance
            }
            
            candidates.append(candidate)
        
        # Sort by final score (descending)
        candidates.sort(key=lambda x: x['final_score'], reverse=True)
        
        logger.info(f"Found {len(candidates)} parent candidates")
        
        return candidates
    
    def recommend_parent(
        self,
        child_id: str,
        top_k: int = 5
    ) -> List[Dict]:
        """Get top parent recommendations for a child company.
        
        Args:
            child_id: Child company ID
            top_k: Number of recommendations to return
            
        Returns:
            List of top recommendations with scores
        """
        # Find candidates (search more than top_k for better results)
        candidates = self.find_parent_candidates(
            child_id=child_id,
            n_candidates=max(20, top_k * 2),
            filter_type="parent"
        )
        
        # Return top K
        return candidates[:top_k]
    
    def batch_recommend_parents(
        self,
        child_ids: List[str],
        top_k: int = 5
    ) -> Dict[str, List[Dict]]:
        """Get parent recommendations for multiple children.
        
        Args:
            child_ids: List of child company IDs
            top_k: Number of recommendations per child
            
        Returns:
            Dictionary mapping child_id to recommendations
        """
        logger.info(f"Batch processing {len(child_ids)} companies...")
        
        results = {}
        
        for i, child_id in enumerate(child_ids, 1):
            try:
                recommendations = self.recommend_parent(child_id, top_k=top_k)
                results[child_id] = recommendations
                
                if i % 10 == 0:
                    logger.info(f"  Processed {i}/{len(child_ids)} companies")
            
            except Exception as e:
                logger.error(f"Error processing {child_id}: {e}")
                results[child_id] = []
        
        logger.info(f"✅ Batch processing complete")
        
        return results
    
    def evaluate_recommendation(
        self,
        child_id: str,
        true_parent_id: str,
        top_k: int = 5
    ) -> Dict:
        """Evaluate a single recommendation against ground truth.
        
        Args:
            child_id: Child company ID
            true_parent_id: True parent company ID
            top_k: Number of recommendations to check
            
        Returns:
            Dictionary with evaluation metrics
        """
        recommendations = self.recommend_parent(child_id, top_k=top_k)
        
        # Check if true parent is in recommendations
        recommended_ids = [r['parent_id'] for r in recommendations]
        
        found = true_parent_id in recommended_ids
        rank = recommended_ids.index(true_parent_id) + 1 if found else None
        
        # Get score for true parent
        true_parent_score = None
        if found:
            for rec in recommendations:
                if rec['parent_id'] == true_parent_id:
                    true_parent_score = rec['final_score']
                    break
        
        return {
            'child_id': child_id,
            'true_parent_id': true_parent_id,
            'found_in_top_k': found,
            'rank': rank,
            'score': true_parent_score,
            'top_1_correct': rank == 1 if rank else False
        }


def main():
    """Main execution function for testing."""
    logger.info("=" * 60)
    logger.info("Testing Recommendation Engine")
    logger.info("=" * 60)
    
    # Initialize engine
    engine = RecommendationEngine()
    
    # Load ground truth
    logger.info("\nLoading ground truth relationships...")
    relationships_df = pd.read_csv("data/ground_truth/relationships.csv")
    
    # Test on a few examples
    test_samples = relationships_df.head(5)
    
    logger.info(f"\nTesting on {len(test_samples)} sample relationships...")
    
    for idx, row in test_samples.iterrows():
        child_id = row['child_id']
        true_parent_id = row['parent_id']
        
        logger.info("\n" + "=" * 60)
        
        # Get child info
        child_data = engine.get_company_data(child_id)
        parent_data = engine.get_company_data(true_parent_id)
        
        logger.info(f"Child Company: {child_data['name']}")
        logger.info(f"  ID: {child_id}")
        logger.info(f"  Country: {child_data['country']}")
        logger.info(f"  Email: {child_data['email_domain']}")
        
        logger.info(f"\nTrue Parent: {parent_data['name']}")
        logger.info(f"  ID: {true_parent_id}")
        logger.info(f"  Country: {parent_data['country']}")
        
        # Get recommendations
        logger.info(f"\nTop 5 Parent Recommendations:")
        recommendations = engine.recommend_parent(child_id, top_k=5)
        
        for i, rec in enumerate(recommendations, 1):
            is_correct = "✅ CORRECT!" if rec['parent_id'] == true_parent_id else ""
            
            logger.info(f"\n{i}. {rec['parent_name']} {is_correct}")
            logger.info(f"   ID: {rec['parent_id']}")
            logger.info(f"   Final Score: {rec['final_score']:.4f}")
            logger.info(f"   - Cosine Similarity: {rec['scores']['cosine_similarity']:.4f}")
            logger.info(f"   - Geo Similarity: {rec['scores']['geo_similarity']:.4f}")
            logger.info(f"   - Name Match: {rec['scores']['name_match']:.4f}")
            logger.info(f"   Country: {rec['parent_country']}")
        
        # Evaluate
        eval_result = engine.evaluate_recommendation(child_id, true_parent_id, top_k=5)
        
        logger.info(f"\nEvaluation:")
        logger.info(f"  Found in Top 5: {eval_result['found_in_top_k']}")
        logger.info(f"  Rank: {eval_result['rank']}")
        logger.info(f"  Top-1 Correct: {eval_result['top_1_correct']}")
    
    logger.info("\n" + "=" * 60)
    logger.info("✅ Recommendation Engine Test Complete!")
    logger.info("=" * 60)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    main()
