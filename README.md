# TailorTalk - Saree Similarity Search Agent

An AI-driven chat agent designed to retrieve visually similar sarees from a catalogue based on user-provided images. The search matches on fine-grained details such as fabric, print, color, and border/pallu work.

## Directory Structure

* `app.py`: Streamlit chat frontend and UI rendering.
* `agent.py`: Native Gemini SDK integration and tool routing logic.
* `search_tool.py`: Two-stage FAISS search and color re-ranking.
* `embeddings.py`: CLIP embedding generation and color histogram extraction.
* `build_index.py`: Script to process the dataset and generate the vector index.
* `config.py`: Centralized configuration for paths, model choices, and weighting parameters.
* `data/`: Directory for downloaded dataset images.
* `index/`: Stores the compiled FAISS index, color histograms, and metadata.
* `data.csv`: Source catalogue containing website links and metadata.

## Setup Instructions

1. **Dataset Setup**: Download the dataset and place the images in the `data/` directory.
2. **Dependencies**: 
   ```bash
   pip install -r requirements.txt