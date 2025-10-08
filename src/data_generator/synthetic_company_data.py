"""Main script to generate synthetic company dataset."""

import json
import pandas as pd
from pathlib import Path
from typing import List
import logging
from tqdm import tqdm

from .company_generator import CompanyGenerator
from .relationship_generator import RelationshipGenerator
from .models import Company, Relationship, CompanyDataset
from ..utils.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SyntheticDataGenerator:
    """Orchestrate synthetic data generation."""
    
    def __init__(self, seed: int = 42):
        """Initialize data generator."""
        self.seed = seed
        self.company_gen = CompanyGenerator(seed=seed)
        self.relation_gen = RelationshipGenerator()
        
    def generate_dataset(
        self,
        num_parents: int = None,
        num_children_per_parent: tuple = (3, 6),
        num_noise: int = None
    ) -> CompanyDataset:
        """Generate complete synthetic dataset.
        
        Args:
            num_parents: Number of parent companies (default from config)
            num_children_per_parent: Range of children per parent (min, max)
            num_noise: Number of noise companies (default from config)
            
        Returns:
            CompanyDataset with companies and relationships
        """
        # Use config defaults if not provided
        num_parents = num_parents or settings.num_parent_companies
        num_noise = num_noise or settings.num_noise_companies
        
        logger.info("=" * 60)
        logger.info("Starting Synthetic Data Generation")
        logger.info("=" * 60)
        logger.info(f"Target: {num_parents} parents, {num_children_per_parent} children/parent, {num_noise} noise")
        
        companies = []
        
        # 1. Generate parent companies
        logger.info(f"\n📊 Generating {num_parents} parent companies...")
        for i in tqdm(range(num_parents), desc="Parents"):
            parent = self.company_gen.generate_parent_company()
            companies.append(parent)
            
            # Generate children for this parent
            num_children = random.randint(*num_children_per_parent)
            for j in range(num_children):
                child = self.company_gen.generate_child_company(parent, j)
                companies.append(child)
        
        # 2. Generate noise companies
        logger.info(f"\n📊 Generating {num_noise} noise companies...")
        for i in tqdm(range(num_noise), desc="Noise"):
            noise = self.company_gen.generate_noise_company()
            companies.append(noise)
        
        # 3. Generate relationships
        logger.info(f"\n🔗 Generating relationships...")
        relationships = self.relation_gen.generate_relationships(companies)
        
        # 4. Create dataset
        dataset = CompanyDataset(
            companies=companies,
            relationships=relationships,
            metadata={
                "num_parents": num_parents,
                "num_children": len([c for c in companies if c.company_type == "child"]),
                "num_noise": num_noise,
                "total_companies": len(companies),
                "total_relationships": len(relationships),
                "generation_date": "2025-10-08",
                "seed": self.seed,
                "version": "1.0"
            }
        )
        
        logger.info("\n" + "=" * 60)
        logger.info("✅ Data Generation Complete!")
        logger.info("=" * 60)
        logger.info(f"Total Companies: {len(companies)}")
        logger.info(f"  - Parents: {len([c for c in companies if c.company_type == 'parent'])}")
        logger.info(f"  - Children: {len([c for c in companies if c.company_type == 'child'])}")
        logger.info(f"  - Noise: {len([c for c in companies if c.company_type == 'noise'])}")
        logger.info(f"Total Relationships: {len(relationships)}")
        logger.info("=" * 60)
        
        return dataset
    
    def save_dataset(self, dataset: CompanyDataset, output_dir: Path = None):
        """Save dataset to CSV and JSON files.
        
        Args:
            dataset: CompanyDataset to save
            output_dir: Output directory (default: data/raw)
        """
        output_dir = output_dir or Path("data/raw")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save companies to CSV
        companies_df = pd.DataFrame([c.model_dump() for c in dataset.companies])
        companies_path = output_dir / "companies.csv"
        companies_df.to_csv(companies_path, index=False)
        logger.info(f"💾 Saved companies to: {companies_path}")
        
        # Save relationships to CSV (ground truth)
        if dataset.relationships:
            relationships_df = pd.DataFrame([r.model_dump() for r in dataset.relationships])
            ground_truth_dir = Path("data/ground_truth")
            ground_truth_dir.mkdir(parents=True, exist_ok=True)
            relationships_path = ground_truth_dir / "relationships.csv"
            relationships_df.to_csv(relationships_path, index=False)
            logger.info(f"💾 Saved relationships to: {relationships_path}")
        
        # Save full dataset as JSON
        dataset_path = output_dir / "dataset.json"
        with open(dataset_path, 'w') as f:
            json.dump(dataset.model_dump(), f, indent=2, default=str)
        logger.info(f"💾 Saved full dataset to: {dataset_path}")
        
        # Save metadata
        metadata_path = output_dir / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(dataset.metadata, f, indent=2)
        logger.info(f"💾 Saved metadata to: {metadata_path}")
        
        # Print summary statistics
        self._print_statistics(dataset)
    
    def _print_statistics(self, dataset: CompanyDataset):
        """Print dataset statistics."""
        companies_df = pd.DataFrame([c.model_dump() for c in dataset.companies])
        
        logger.info("\n" + "=" * 60)
        logger.info("📈 Dataset Statistics")
        logger.info("=" * 60)
        
        # Company type distribution
        logger.info("\nCompany Types:")
        for ctype, count in companies_df['company_type'].value_counts().items():
            logger.info(f"  {ctype}: {count}")
        
        # Industry distribution
        logger.info("\nTop Industries:")
        for industry, count in companies_df['industry'].value_counts().head(5).items():
            logger.info(f"  {industry}: {count}")
        
        # Country distribution
        logger.info("\nTop Countries:")
        for country, count in companies_df['country'].value_counts().head(5).items():
            logger.info(f"  {country}: {count}")
        
        # Relationship types
        if dataset.relationships:
            relationships_df = pd.DataFrame([r.model_dump() for r in dataset.relationships])
            logger.info("\nRelationship Types:")
            for rtype, count in relationships_df['relationship_type'].value_counts().items():
                logger.info(f"  {rtype}: {count}")
            
            logger.info(f"\nAverage Confidence: {relationships_df['confidence'].mean():.3f}")
        
        logger.info("=" * 60)


import random

def main():
    """Main execution function."""
    logger.info("🚀 Starting Synthetic Company Data Generation")
    
    # Create generator
    generator = SyntheticDataGenerator(seed=42)
    
    # Generate dataset
    dataset = generator.generate_dataset(
        num_parents=settings.num_parent_companies,
        num_children_per_parent=(3, 5),  # 3-5 children per parent
        num_noise=settings.num_noise_companies
    )
    
    # Save dataset
    generator.save_dataset(dataset)
    
    logger.info("\n✅ All done! Dataset ready for use.")
    logger.info("\nNext steps:")
    logger.info("1. Explore data: check data/raw/companies.csv")
    logger.info("2. Review relationships: check data/ground_truth/relationships.csv")
    logger.info("3. Continue to Phase 3: Feature Engineering")


if __name__ == "__main__":
    main()
