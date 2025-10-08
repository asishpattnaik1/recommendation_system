# Setup Guide

## Quick Start

### 1. Install Dependencies

Using pip:
```bash
pip install -r requirements.txt
```

Using uv (faster):
```bash
uv pip install -r requirements.txt
```

### 2. Verify Installation

```bash
python main.py
```

### 3. Optional: Install Development Dependencies

```bash
pip install -e ".[dev]"
```

### 4. Optional: Install UI Dependencies

```bash
pip install -e ".[ui]"
```

## Project Structure

```
recommendation_system/
├── src/                          # Source code
│   ├── data_generator/          # Synthetic data generation
│   ├── features/                # Feature engineering & embeddings
│   ├── database/                # Vector database operations
│   ├── search/                  # Similarity search logic
│   ├── scoring/                 # Relationship scoring
│   ├── api/                     # FastAPI REST API
│   ├── evaluation/              # Metrics and evaluation
│   └── utils/                   # Configuration & utilities
├── data/                        # Data storage
│   ├── raw/                     # Raw synthetic data
│   ├── processed/               # Processed features
│   └── ground_truth/            # Labeled relationships
├── models/                      # Model artifacts
│   └── embeddings/              # Pre-trained embeddings
├── notebooks/                   # Jupyter notebooks for analysis
├── tests/                       # Unit and integration tests
├── main.py                      # Main entry point
└── .env                         # Environment configuration
```

## Configuration

Edit `.env` file to customize:
- Vector database settings
- Embedding model selection
- Scoring weights (alpha, beta, gamma)
- Data generation parameters
- API configuration

## Next Steps

Follow the implementation phases in README.md:
1. ✅ Phase 1: Project Setup (COMPLETE)
2. 🔄 Phase 2: Synthetic Data Generation (NEXT)
3. ⏳ Phase 3: Feature Engineering
4. ⏳ Phase 4: Vector Database Setup
5. ⏳ Phase 5: Similarity Search & Scoring
6. ⏳ Phase 6: API & Interface
7. ⏳ Phase 7: Evaluation & Validation
8. ⏳ Phase 8: Deployment

## Testing

Run tests:
```bash
pytest tests/
```

With coverage:
```bash
pytest --cov=src tests/
```

## Docker

Build and run with Docker:
```bash
docker-compose up --build
```

## Troubleshooting

### Issue: PyTorch installation fails
Solution: Install PyTorch separately first:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### Issue: ChromaDB SQLite errors
Solution: Ensure you have write permissions in the data directory

### Issue: Model download fails
Solution: Models will be downloaded on first run. Ensure internet connectivity.
