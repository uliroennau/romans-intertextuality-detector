"""
src package for the NT Intertextuality Detector.

Modules:
    data_loader  - Load and validate verse JSON files
    preprocessor - Text cleaning and normalization utilities
    embedder     - Sentence-transformer embedding wrapper
    matcher      - Stage 1: lexical overlap matching
    retriever    - Stage 2: FAISS semantic similarity search
    classifier   - Stage 3: SVM tier classification
    pipeline     - Orchestrates all three stages end-to-end
"""
