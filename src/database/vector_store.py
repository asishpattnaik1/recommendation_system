"""Vector database operations using ChromaDB."""

import logging
import json
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import numpy as np
import chromadb
from chromadb.config import Settings
import pandas as pd

from ..utils.config import settings

logger = logging.getLogger(__name__)


class VectorStore:
    """Manage vector database operations with ChromaDB."""
    
    def __init__(
        self,
        persist_directory: str = None,
        collection_name: str = None
    ):
        """Initialize ChromaDB vector store.
        
        Args:
            persist_directory: Directory to persist the database
            collection_name: Name of the collection
        """
        self.persist_directory = persist_directory or settings.vector_db_path
        self.collection_name = collection_name or settings.collection_name
        
        # Ensure persist directory exists
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Initializing ChromaDB at: {self.persist_directory}")
        
        # Initialize ChromaDB client with persistence
        self.client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        self.collection = None
        logger.info("ChromaDB client initialized")
    
    def create_collection(
        self,
        dimension: int = None,
        distance_metric: str = "cosine"
    ) -> chromadb.Collection:
        """Create or get collection.
        
        Args:
            dimension: Expected embedding dimension
            distance_metric: Distance metric (cosine, l2, ip)
            
        Returns:
            ChromaDB collection
        """
        logger.info(f"Creating collection: {self.collection_name}")
        
        # Delete existing collection if it exists
        try:
            self.client.delete_collection(name=self.collection_name)
            logger.info(f"Deleted existing collection: {self.collection_name}")
        except:
            pass
        
        # Create new collection
        metadata = {
            "hnsw:space": distance_metric  # cosine, l2, or ip (inner product)
        }
        
        if dimension:
            metadata["dimension"] = dimension
        
        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata=metadata
        )
        
        logger.info(f"✅ Collection created: {self.collection_name}")
        return self.collection
    
    def get_collection(self) -> chromadb.Collection:
        """Get existing collection.
        
        Returns:
            ChromaDB collection
        """
        if self.collection is None:
            self.collection = self.client.get_collection(
                name=self.collection_name
            )
        return self.collection
    
    def add_companies(
        self,
        company_ids: List[str],
        embeddings: np.ndarray,
        metadata: List[Dict],
        batch_size: int = 100
    ) -> None:
        """Add companies to the vector database.
        
        Args:
            company_ids: List of company IDs
            embeddings: Numpy array of embeddings (n_companies, embedding_dim)
            metadata: List of metadata dictionaries
            batch_size: Batch size for insertion
        """
        if self.collection is None:
            raise ValueError("Collection not initialized. Call create_collection() first.")
        
        n_companies = len(company_ids)
        logger.info(f"Adding {n_companies} companies to vector database...")
        
        # Convert embeddings to list of lists
        embeddings_list = embeddings.tolist()
        
        # Add in batches
        for i in range(0, n_companies, batch_size):
            end_idx = min(i + batch_size, n_companies)
            batch_ids = company_ids[i:end_idx]
            batch_embeddings = embeddings_list[i:end_idx]
            batch_metadata = metadata[i:end_idx]
            
            self.collection.add(
                ids=batch_ids,
                embeddings=batch_embeddings,
                metadatas=batch_metadata
            )
            
            logger.info(f"  Added batch {i//batch_size + 1}/{(n_companies-1)//batch_size + 1}")
        
        logger.info(f"✅ Successfully added {n_companies} companies to database")
    
    def search(
        self,
        query_embedding: np.ndarray,
        n_results: int = 10,
        where: Dict = None,
        where_document: Dict = None
    ) -> Dict:
        """Search for similar companies.
        
        Args:
            query_embedding: Query embedding vector
            n_results: Number of results to return
            where: Metadata filter
            where_document: Document filter
            
        Returns:
            Dictionary with ids, distances, and metadata
        """
        if self.collection is None:
            self.collection = self.get_collection()
        
        # Convert to list if numpy array
        if isinstance(query_embedding, np.ndarray):
            query_embedding = query_embedding.tolist()
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where,
            where_document=where_document
        )
        
        return results
    
    def search_by_id(
        self,
        company_id: str,
        n_results: int = 10,
        where: Dict = None
    ) -> Dict:
        """Search for similar companies using a company ID.
        
        Args:
            company_id: ID of the company to use as query
            n_results: Number of results to return (excludes query company)
            where: Metadata filter
            
        Returns:
            Dictionary with ids, distances, and metadata
        """
        if self.collection is None:
            self.collection = self.get_collection()
        
        # Get the company's embedding
        result = self.collection.get(
            ids=[company_id],
            include=["embeddings"]
        )
        
        if not result['ids'] or len(result['embeddings']) == 0:
            raise ValueError(f"Company {company_id} not found in database")
        
        query_embedding = result['embeddings'][0]
        
        # Search for similar companies (n_results + 1 to exclude self)
        results = self.search(
            query_embedding=query_embedding,
            n_results=n_results + 1,
            where=where
        )
        
        # Remove the query company from results
        filtered_results = {
            'ids': [],
            'distances': [],
            'metadatas': []
        }
        
        for i, result_id in enumerate(results['ids'][0]):
            if result_id != company_id:
                filtered_results['ids'].append(result_id)
                filtered_results['distances'].append(results['distances'][0][i])
                filtered_results['metadatas'].append(results['metadatas'][0][i])
        
        # Limit to n_results
        filtered_results['ids'] = filtered_results['ids'][:n_results]
        filtered_results['distances'] = filtered_results['distances'][:n_results]
        filtered_results['metadatas'] = filtered_results['metadatas'][:n_results]
        
        return filtered_results
    
    def get_company(self, company_id: str) -> Dict:
        """Get company by ID.
        
        Args:
            company_id: Company ID
            
        Returns:
            Dictionary with company data
        """
        if self.collection is None:
            self.collection = self.get_collection()
        
        result = self.collection.get(
            ids=[company_id],
            include=["embeddings", "metadatas"]
        )
        
        if not result['ids']:
            raise ValueError(f"Company {company_id} not found")
        
        return {
            'id': result['ids'][0],
            'embedding': result['embeddings'][0],
            'metadata': result['metadatas'][0]
        }
    
    def count(self) -> int:
        """Get total number of companies in database.
        
        Returns:
            Number of companies
        """
        if self.collection is None:
            self.collection = self.get_collection()
        
        return self.collection.count()
    
    def delete_collection(self) -> None:
        """Delete the collection."""
        logger.info(f"Deleting collection: {self.collection_name}")
        self.client.delete_collection(name=self.collection_name)
        self.collection = None
        logger.info("Collection deleted")
    
    def reset(self) -> None:
        """Reset the entire database."""
        logger.warning("Resetting entire database!")
        self.client.reset()
        self.collection = None
        logger.info("Database reset complete")


def load_companies_to_vectordb(
    companies_csv: str = "data/raw/companies.csv",
    features_npy: str = "data/processed/company_features.npy",
    metadata_json: str = "data/processed/feature_metadata.json",
    persist_directory: str = None,
    collection_name: str = None
) -> VectorStore:
    """Load companies into vector database.
    
    Args:
        companies_csv: Path to companies CSV
        features_npy: Path to features numpy file
        metadata_json: Path to feature metadata JSON
        persist_directory: Vector DB persist directory
        collection_name: Collection name
        
    Returns:
        VectorStore instance
    """
    logger.info("=" * 60)
    logger.info("Loading Companies into Vector Database")
    logger.info("=" * 60)
    
    # Load data
    logger.info(f"Loading companies from: {companies_csv}")
    companies_df = pd.read_csv(companies_csv)
    
    logger.info(f"Loading features from: {features_npy}")
    features = np.load(features_npy)
    
    logger.info(f"Loading metadata from: {metadata_json}")
    with open(metadata_json, 'r') as f:
        feature_metadata = json.load(f)
    
    logger.info(f"Companies: {len(companies_df)}, Features: {features.shape}")
    
    # Initialize vector store
    vector_store = VectorStore(
        persist_directory=persist_directory,
        collection_name=collection_name
    )
    
    # Create collection
    vector_store.create_collection(
        dimension=feature_metadata['total_dim'],
        distance_metric="cosine"
    )
    
    # Prepare data
    company_ids = companies_df['id'].tolist()
    
    # Create metadata for each company (store important fields)
    metadata_list = []
    for _, row in companies_df.iterrows():
        meta = {
            'name': row['name'],
            'city': row['city'],
            'country': row['country'],
            'company_type': row['company_type'],
            'email_domain': row['email_domain'],
            'suffix': row['suffix']
        }
        
        # Add optional fields
        if pd.notna(row.get('prefix')):
            meta['prefix'] = row['prefix']
        if pd.notna(row.get('industry')):
            meta['industry'] = row['industry']
        
        metadata_list.append(meta)
    
    # Add to database
    vector_store.add_companies(
        company_ids=company_ids,
        embeddings=features,
        metadata=metadata_list,
        batch_size=100
    )
    
    # Verify
    count = vector_store.count()
    logger.info(f"\n✅ Database loaded successfully!")
    logger.info(f"Total companies in database: {count}")
    
    return vector_store


def main():
    """Main execution function."""
    logger.info("🚀 Setting up ChromaDB Vector Database")
    
    # Load companies into vector database
    vector_store = load_companies_to_vectordb()
    
    # Test search
    logger.info("\n" + "=" * 60)
    logger.info("Testing Vector Search")
    logger.info("=" * 60)
    
    # Get a random child company
    companies_df = pd.read_csv("data/raw/companies.csv")
    child_companies = companies_df[companies_df['company_type'] == 'child']
    test_company = child_companies.iloc[0]
    
    logger.info(f"\nTest Query Company:")
    logger.info(f"  ID: {test_company['id']}")
    logger.info(f"  Name: {test_company['name']}")
    logger.info(f"  Type: {test_company['company_type']}")
    logger.info(f"  Country: {test_company['country']}")
    
    # Search for similar companies
    results = vector_store.search_by_id(
        company_id=test_company['id'],
        n_results=5
    )
    
    logger.info(f"\nTop 5 Similar Companies:")
    for i, (result_id, distance, metadata) in enumerate(zip(
        results['ids'], 
        results['distances'], 
        results['metadatas']
    ), 1):
        similarity = 1 - distance  # Convert distance to similarity
        logger.info(f"\n{i}. {metadata['name']}")
        logger.info(f"   ID: {result_id}")
        logger.info(f"   Similarity: {similarity:.4f}")
        logger.info(f"   Type: {metadata['company_type']}")
        logger.info(f"   Country: {metadata['country']}")
    
    logger.info("\n" + "=" * 60)
    logger.info("✅ ChromaDB Setup Complete!")
    logger.info("=" * 60)
    logger.info("\nNext steps:")
    logger.info("1. Implement similarity scoring module")
    logger.info("2. Build recommendation API")
    logger.info("3. Evaluate with ground truth data")
    logger.info("=" * 60)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    main()
