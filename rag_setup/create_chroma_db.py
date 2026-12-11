"""
Build the RAG vector store: data/calories.csv  ->  ChromaDB collection "nutrition_db" in ./chroma

Same approach as the course's rag_setup.ipynb: one document per food item with rich text for
semantic search, plus metadata for exact values. Embeddings use OpenAI's text-embedding-3-small
through Chroma's OpenAIEmbeddingFunction (needs OPENAI_API_KEY; embedding all foods costs well under
a cent). A local ONNX model was used before, but it pushed the 512 MB Render free tier out of memory.

Usage (from the repo root):
    python rag_setup/create_chroma_db.py
"""

import csv
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "data" / "calories.csv"
CHROMA_PATH = ROOT / "chroma"
COLLECTION_NAME = "nutrition_db"
EMBED_MODEL = "text-embedding-3-small"
load_dotenv(ROOT / ".env")  # local runs; on Render OPENAI_API_KEY comes from the dashboard


def embedding_function() -> OpenAIEmbeddingFunction:
    """Embeddings for both building and querying the store (must be the same model)."""
    return OpenAIEmbeddingFunction(model_name=EMBED_MODEL, api_key_env_var="OPENAI_API_KEY")


# Data cleaning: known wrong rows in the Kaggle CSV, fixed at build time so the CSV stays the original.
# (FoodCategory, FoodItem) -> correct kcal per 100 g (USDA FoodData Central values).
CORRECTIONS = {
    ("BakingIngredients", "Egg"): 143,  # CSV says 97; a raw whole egg is ~143 kcal/100 g
    ("Spreads", "Egg"): 143,  # duplicate of the whole-egg row with the same wrong value
}
# Common breakfast items missing from the CSV.
EXTRA_ROWS = [
    {"FoodCategory": "BakingIngredients", "FoodItem": "Boiled Egg", "per100grams": "100g",
     "Cals_per100grams": "155 cal", "KJ_per100grams": "649 kJ"},
]


def _rows(csv_path: Path):
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fixed = CORRECTIONS.get((row["FoodCategory"], row["FoodItem"]))
            if fixed is not None:
                row = {**row, "Cals_per100grams": f"{fixed} cal", "KJ_per100grams": f"{round(fixed * 4.184)} kJ"}
            yield row
    yield from EXTRA_ROWS


def _number(value: str, unit: str) -> float:
    try:
        return float(value.replace(unit, "").strip())
    except (AttributeError, ValueError):
        return 0.0


def prepare_nutrition_documents(csv_path: Path = CSV_PATH) -> dict:
    """Convert the nutrition CSV into ChromaDB-ready documents, metadata and ids."""
    documents, metadatas, ids = [], [], []
    for index, row in enumerate(_rows(csv_path)):
        cals = _number(row["Cals_per100grams"], "cal")
        kj = _number(row["KJ_per100grams"], "kJ")
        cals_txt = f"{cals:g}"
        documents.append(
            f"Food: {row['FoodItem']}\n"
            f"Category: {row['FoodCategory']}\n"
            "Nutritional Information:\n"
            f"- Calories: {cals_txt} per 100g\n"
            f"- Energy: {kj:g} kJ per 100g\n"
            f"- Serving size reference: {row['per100grams']}\n\n"
            f"This is a {row['FoodCategory'].lower()} food item that provides "
            f"{cals_txt} calories per 100 grams."
        )
        metadatas.append(
            {
                "food_item": row["FoodItem"].lower(),
                "food_category": row["FoodCategory"].lower(),
                "calories_per_100g": cals,
                "kj_per_100g": kj,
                "serving_info": row["per100grams"],
                "keywords": f"{row['FoodItem'].lower()} {row['FoodCategory'].lower()}".replace(" ", "_"),
            }
        )
        ids.append(f"food_{index}")
    return {"documents": documents, "metadatas": metadatas, "ids": ids}


def setup_nutrition_chromadb(chroma_path: Path = CHROMA_PATH, collection_name: str = COLLECTION_NAME):
    """Create (or recreate) and populate the ChromaDB collection."""
    client = chromadb.PersistentClient(path=str(chroma_path))
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"description": "Nutrition database with calorie and food information"},
        embedding_function=embedding_function(),
    )
    data = prepare_nutrition_documents()
    batch = 500  # add in batches to keep memory low
    for i in range(0, len(data["ids"]), batch):
        collection.add(
            documents=data["documents"][i : i + batch],
            metadatas=data["metadatas"][i : i + batch],
            ids=data["ids"][i : i + batch],
        )
    print(f"Added {collection.count()} food items to ChromaDB collection '{collection_name}' at {chroma_path}")
    return collection


if __name__ == "__main__":
    col = setup_nutrition_chromadb()
    res = col.query(query_texts=["banana"], n_results=3)
    print("\nTest query 'banana':")
    for meta in res["metadatas"][0]:
        print(" -", meta["food_item"], "|", meta["food_category"], "|", meta["calories_per_100g"], "kcal/100g")
