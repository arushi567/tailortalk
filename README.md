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

### 1. Dataset Setup

Download the dataset and place the images in the `data/` directory.

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Create a `.streamlit/secrets.toml` file based on the provided example file and add your Gemini API key:

```toml
GEMINI_API_KEY = "your_key_here"
```

### 4. Build the Index

Run the embedding script (requires internet access on the first run to download the CLIP model weights):

```bash
python build_index.py --data-dir data --out-dir index
```

### 5. Run the Application

```bash
streamlit run app.py
```

## Technical Stack

### Embeddings

**CLIP (`open_clip`, ViT-B-32)**

Chosen for its proven reliability in image-text alignment and visual feature extraction while remaining computationally efficient for CPU deployment.

### Vector Store

**FAISS (`IndexFlatIP`)**

Provides exact, brute-force inner-product search, which is optimal for accuracy on a dataset of this size without the overhead of an approximate index.

### Agent Framework

**Google GenAI SDK (`gemini-3.5-flash`)**

Utilizes native function calling to evaluate user intent and route execution to the search tool only when a visual match is explicitly requested. LangChain was removed to minimize dependencies and reduce overhead.

### Frontend

**Streamlit**

Features custom HTML/CSS cards to display resulting images alongside their similarity scores and direct purchase links parsed from the source CSV.

## Search Quality Methodology

Standard full-image CLIP embeddings often return generalized results. To ensure strict visual similarity for this specific catalogue, a two-stage approach was implemented.

### 1. Region-Weighted Embeddings

The vector for each item is a composite of three separate embeddings:

* Full image: **50%**
* Bottom border crop: **25%**
* Pallu/right-strip crop: **25%**

This forces the model to weigh structural garment details rather than just the overall image composition.

### 2. Color Re-ranking

FAISS retrieves a broad candidate pool (**top 50**) based on cosine similarity. These candidates are then re-ranked using a weighted blend of:

* CLIP similarity score: **70%**
* HSV color histogram correlation: **30%**

This corrects CLIP's occasional leniency regarding color mapping, ensuring the final output matches the user's expected shade.

## Assumptions and Trade-offs

### Image Cropping

The 25% border/pallu crop assumption relies on consistent, flat-lay product photography. Variations in drapery or angled model shots may reduce the effectiveness of the regional weighting.

### Metadata Loading

The application reads `data.csv` into memory via Pandas at runtime to fetch purchase links. For a substantially larger catalogue, this would need to be migrated to a proper relational database to avoid memory constraints.

### API Rate Limiting

The application utilizes the free tier of the Gemini API. Explicit error handling has been added to gracefully manage:

* `429 Resource Exhausted`
* `503 Unavailable`

exceptions if demand spikes during testing.

## Deployment

* **GitHub Repository:** https://github.com/arushi567/tailortalk
* **Live Application:** https://tailortalk-jtvcr3cy8hhkdpln23pvfp.streamlit.app