import os
import json
from google import genai
import faiss
import numpy as np

DEFAULT_EMBED_MODEL = "gemini-embedding-001"

def _get_client():
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("Set GEMINI_API_KEY or GOOGLE_API_KEY in your environment.")
    return genai.Client(api_key=api_key)

def _get_embedding_model(client):
    # Allow override for experiments/custom deployments.
    env_model = os.getenv("GEMINI_EMBED_MODEL")
    if env_model:
        return env_model

    # Prefer the current stable embedding model.
    preferred = DEFAULT_EMBED_MODEL
    try:
        available = []
        for model in client.models.list():
            name = getattr(model, "name", "") or ""
            if "embedding" in name:
                available.append(name.split("/")[-1])
        if preferred in available:
            return preferred
        if available:
            return available[0]
    except Exception:
        # If listing fails, still try the default model directly.
        pass

    return preferred

def load_knowledge_base():
    with open("data/knowledge_base.txt", "r", encoding="utf-8") as f:
        text = f.read().strip()
    return [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]

def load_listing_chunks():
    with open("data/listings.json", "r", encoding="utf-8") as f:
        listings = json.load(f)

    chunks = []
    for listing in listings:
        chunks.append(
            " | ".join(
                [
                    f"Property ID: {listing.get('property_id', 'N/A')}",
                    f"Location: {listing.get('location', 'N/A')}",
                    f"Price: {listing.get('price', 'N/A')}",
                    f"Carpet Area Sqft: {listing.get('carpet_area_sqft', 'N/A')}",
                    f"Property Type: {listing.get('property_type', 'N/A')}",
                    f"Legal Status: {listing.get('legal_status', 'N/A')}",
                    f"Expected Rent: {listing.get('expected_rent', 'N/A')}",
                ]
            )
        )
    return chunks

def create_vector_store():
    client = _get_client()
    embed_model = _get_embedding_model(client)
    chunks = load_knowledge_base() + load_listing_chunks()
    if not chunks:
        raise ValueError("No content found in data/knowledge_base.txt or data/listings.json.")

    response = client.models.embed_content(
        model=embed_model,
        contents=chunks
    )
    embeddings = [embedding.values for embedding in response.embeddings]

    dimension = len(embeddings[0])
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings).astype("float32"))

    return index, chunks

def retrieve_context(query, index, chunks, top_k=1):
    if not chunks:
        return ""
    client = _get_client()
    embed_model = _get_embedding_model(client)
    top_k = max(1, min(top_k, len(chunks)))

    response = client.models.embed_content(
        model=embed_model,
        contents=query
    )

    query_vector = np.array([response.embeddings[0].values]).astype("float32")

    distances, indices = index.search(query_vector, top_k)

    retrieved_chunks = [chunks[i] for i in indices[0]]

    return "\n\n".join(retrieved_chunks)
