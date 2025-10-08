# Parent-Child Company Relationship Recommendation System

## Overview

This project implements a recommendation system designed to infer **parent-child company relationships** using a **vector database** and similarity search. Using features like name, address, email, latitude, longitude, suffix, and prefix, it creates embeddings for each company and computes a composite relationship score.

---

## 🚀 Step-by-Step Implementation Plan

### Phase 1: Project Setup & Dependencies (Week 1)

#### Step 1.1: Environment Setup
- [x] Create Python virtual environment
- [ ] Install core dependencies
- [ ] Set up project structure

**Tools to Use:**
- **Python 3.11+**
- **uv** or **pip** for package management

#### Step 1.2: Install Required Libraries
```bash
# Core ML/NLP
- sentence-transformers (for embeddings)
- transformers (BERT models)
- spacy (NLP processing)

# Vector Database
- chromadb (easiest to start, fully local)
- Alternative: qdrant-client (more scalable)

# Data Processing
- pandas
- numpy
- scikit-learn

# Geospatial
- geopy (for distance calculations)

# Synthetic Data Generation
- faker (for company data)
- mimesis (alternative data generator)

# Utilities
- pydantic (data validation)
- python-dotenv (config management)
- tqdm (progress bars)
```

---

### Phase 2: Synthetic Data Generation (Week 1-2)

#### Step 2.1: Create Data Generator Module
**File:** `src/data_generator/synthetic_company_data.py`

**Features to Generate:**
1. **Company Names**: Realistic business names with prefixes/suffixes
2. **Addresses**: Street, city, state, country
3. **Email Addresses**: Corporate email patterns
4. **Geolocation**: Latitude/Longitude (clustered by regions)
5. **Prefixes**: The, New, Global, International, etc.
6. **Suffixes**: Ltd, LLC, Corp, Inc, Plc, GmbH, etc.

**Parent-Child Relationship Logic:**
- Parent companies: 100-200 records
- Child companies: 500-1000 records (3-5 children per parent)
- Relationships based on:
  - Similar names (e.g., "TechCorp Inc" → "TechCorp UK Ltd")
  - Geographic proximity (within 50-500km)
  - Email domain similarity
  - Shared address components

#### Step 2.2: Create Ground Truth Dataset
Generate a labeled dataset with known parent-child relationships for validation:
- **Format**: CSV with columns: `child_id`, `parent_id`, `relationship_type`, `confidence`
- **Size**: ~500-1000 company pairs with relationships

---

### Phase 3: Feature Engineering (Week 2-3)

#### Step 3.1: Text Embedding Pipeline
**File:** `src/features/embedding_generator.py`

**Approach:**
1. **Use Sentence-BERT** (open source, efficient)
   - Model: `all-MiniLM-L6-v2` or `all-mpnet-base-v2`
   - Embed: company name, full address, email domain
   
2. **Create Composite Text Feature:**
   ```python
   text_feature = f"{prefix} {name} {suffix} | {address} | {email_domain}"
   ```

#### Step 3.2: Geospatial Feature Engineering
**File:** `src/features/geo_processor.py`

**Features:**
- Normalize lat/lon coordinates
- Create geohash encoding
- Calculate distance matrices
- Cluster companies by region

#### Step 3.3: Categorical Feature Encoding
**File:** `src/features/categorical_encoder.py`

**Encode:**
- Suffixes (one-hot or embedding)
- Prefixes (one-hot or embedding)
- Country codes
- Industry sectors (if available)

#### Step 3.4: Feature Concatenation
Combine all features into a single vector:
```
[text_embedding (384d)] + [geo_features (2-4d)] + [categorical (10-20d)]
→ Final vector: ~400-500 dimensions
```

---

### Phase 4: Vector Database Setup (Week 3)

#### Step 4.1: Choose Vector Database
**Recommended: ChromaDB** (for simplicity, local, open-source)

**Alternatives:**
- **Qdrant** (Docker, more features, REST API)
- **FAISS** (Facebook, fastest but basic)
- **Milvus** (enterprise-grade but complex setup)

#### Step 4.2: Database Schema
**File:** `src/database/vector_store.py`

**Collections:**
- `companies`: Main company vectors
- `metadata`: Company details (name, address, etc.)

**Indexing:**
- Distance metric: Cosine similarity
- Index type: HNSW (Hierarchical Navigable Small World)

#### Step 4.3: Insert Data Pipeline
Create batch insertion pipeline to load synthetic data into vector DB.

---

### Phase 5: Similarity Search & Scoring (Week 4)

#### Step 5.1: Search Module
**File:** `src/search/similarity_search.py`

**Functions:**
- `find_parent_candidates(child_company_id, top_k=10)`
- Filter by business rules (geo proximity, name patterns)

#### Step 5.2: Relationship Scoring Formula
**File:** `src/scoring/relationship_scorer.py`

```python
def calculate_relationship_score(child, parent, alpha=0.5, beta=0.3, gamma=0.2):
    cosine_sim = vector_similarity(child.embedding, parent.embedding)
    geo_sim = geographic_similarity(child.lat, child.lon, parent.lat, parent.lon)
    name_match = name_suffix_similarity(child.name, parent.name)
    
    return alpha * cosine_sim + beta * geo_sim + gamma * name_match
```

**Geo Similarity:**
- Use Haversine distance
- Convert to similarity score: `1 / (1 + distance_km / 100)`

**Name/Suffix Match:**
- Jaccard similarity on tokens
- Exact suffix match bonus
- Levenshtein distance for fuzzy matching

#### Step 5.3: Hyperparameter Tuning
Use validation set to optimize α, β, γ weights:
- Grid search or Bayesian optimization
- Metrics: Precision@K, Recall@K, MAP (Mean Average Precision)

---

### Phase 6: API & Interface (Week 5)

#### Step 6.1: REST API
**File:** `src/api/main.py`

**Framework:** FastAPI (open-source, modern, fast)

**Endpoints:**
```
POST /api/companies/upload          # Bulk upload companies
GET  /api/companies/{id}/parents    # Find parent candidates
GET  /api/companies/{id}/children   # Find child candidates
POST /api/relationships/validate    # Validate relationship score
GET  /api/health                    # Health check
```

#### Step 6.2: Simple Web UI (Optional)
**Tools:**
- Streamlit (easiest, Python-based)
- Gradio (ML-focused UI)

**Features:**
- Upload company data
- Search for relationships
- Visualize relationship graph
- Adjust scoring weights interactively

---

### Phase 7: Evaluation & Validation (Week 5-6)

#### Step 7.1: Evaluation Metrics
**File:** `src/evaluation/metrics.py`

**Metrics:**
- Precision@K (K=1, 5, 10)
- Recall@K
- Mean Average Precision (MAP)
- NDCG (Normalized Discounted Cumulative Gain)
- F1-Score
- ROC-AUC

#### Step 7.2: Validation Pipeline
- Split data: 70% train, 15% validation, 15% test
- Use ground truth relationships
- Generate confusion matrix
- Analyze false positives/negatives

---

### Phase 8: Deployment & Monitoring (Week 6)

#### Step 8.1: Containerization
**File:** `Dockerfile`

Package application with:
- Python environment
- ChromaDB/Qdrant
- FastAPI server
- Model artifacts

#### Step 8.2: Documentation
- API documentation (Swagger/OpenAPI)
- User guide
- Model card (performance metrics, limitations)

---

## 📁 Recommended Project Structure

```
recommendation_system/
├── src/
│   ├── data_generator/
│   │   ├── __init__.py
│   │   ├── synthetic_company_data.py
│   │   └── relationship_generator.py
│   ├── features/
│   │   ├── __init__.py
│   │   ├── embedding_generator.py
│   │   ├── geo_processor.py
│   │   └── categorical_encoder.py
│   ├── database/
│   │   ├── __init__.py
│   │   └── vector_store.py
│   ├── search/
│   │   ├── __init__.py
│   │   └── similarity_search.py
│   ├── scoring/
│   │   ├── __init__.py
│   │   └── relationship_scorer.py
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   └── routes.py
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── metrics.py
│   └── utils/
│       ├── __init__.py
│       └── config.py
├── data/
│   ├── raw/
│   ├── processed/
│   └── ground_truth/
├── models/
│   └── embeddings/
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_model_evaluation.ipynb
├── tests/
│   ├── test_data_generator.py
│   ├── test_features.py
│   └── test_scoring.py
├── main.py
├── pyproject.toml
├── README.md
├── Dockerfile
└── .env.example
```

---

## 🛠️ Open Source Tools Summary

| Component | Tool | Reason |
|-----------|------|--------|
| Embeddings | Sentence-BERT | Pre-trained, efficient, multilingual |
| Vector DB | ChromaDB | Easy setup, Python-native, no external deps |
| NLP | spaCy | Fast, production-ready |
| Geo Calc | geopy | Standard library for distance |
| Synthetic Data | Faker + Custom Logic | Realistic, controllable |
| API | FastAPI | Modern, async, auto-documentation |
| UI | Streamlit | Rapid prototyping, Python-only |
| Evaluation | scikit-learn | Standard metrics |
| Containerization | Docker | Standard deployment |

---

## 📊 Synthetic Data Generation Strategy

### Company Generation Rules:

1. **Parent Companies (n=200)**
   - Larger corporations
   - Headquarters in major cities
   - Generic/broad names

2. **Child Companies (n=800)**
   - Derived from parent names with variations:
     - Geographic suffix: "TechCorp UK", "TechCorp Asia"
     - Division names: "TechCorp Solutions", "TechCorp Services"
     - Abbreviated: "TC Industries"
   - Located within 100-500km of parent
   - Similar email domains

3. **Noise Companies (n=200)**
   - No parent relationship
   - Random names/locations
   - Test false positive detection

### Ground Truth Labels:
- Direct parent-child: confidence = 1.0
- Subsidiary: confidence = 0.9
- Sister companies: confidence = 0.7
- Potential (weak signals): confidence = 0.5

---

## 🎯 Success Metrics

**Phase 1 Success:** Project setup complete, dependencies installed
**Phase 2 Success:** 1000+ synthetic companies with 500+ labeled relationships
**Phase 3 Success:** Feature pipeline generating ~400d vectors
**Phase 4 Success:** Vector DB operational with <100ms query time
**Phase 5 Success:** Precision@5 > 0.8, Recall@10 > 0.7
**Phase 6 Success:** API responding, basic UI functional
**Phase 7 Success:** Full evaluation report with metrics
**Phase 8 Success:** Dockerized app, documentation complete

---

## 🚦 Getting Started (Quick Start)

```bash
# 1. Set up environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 2. Install dependencies (we'll create this next)
pip install -r requirements.txt

# 3. Generate synthetic data
python -m src.data_generator.synthetic_company_data

# 4. Build features and populate vector DB
python -m src.features.embedding_generator

# 5. Run API server
uvicorn src.api.main:app --reload

# 6. Test recommendations
curl http://localhost:8000/api/companies/1/parents
```

---

## 📚 References

- [Sentence-BERT Paper](https://arxiv.org/abs/1908.10084)
- [ChromaDB Documentation](https://docs.trychroma.com/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Faker Documentation](https://faker.readthedocs.io/)
- [Geopy Documentation](https://geopy.readthedocs.io/)

---

## 🤝 Next Steps

1. Review this implementation plan
2. Set up dependencies (I can help create requirements.txt)
3. Start with Phase 1: Project structure
4. Move to Phase 2: Synthetic data generation
5. Iterate through each phase with testing

---

## License

This template is provided for educational and development use.