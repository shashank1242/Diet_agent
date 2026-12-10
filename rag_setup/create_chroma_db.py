"""
Build the RAG vector store: data/calories.csv  ->  ChromaDB collection "nutrition_db" in ./chroma

Same approach as the course's rag_setup.ipynb: one document per food item with rich text for
semantic search, plus metadata for exact values. Embeddings use Chroma's built-in
all-MiniLM-L6-v2 model (runs locally, so no API key or cost).

Usage (from the repo root):
    python rag_setup/create_chroma_db.py
"""

import csv
from pathlib import Path

import chromadb

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "data" / "calories.csv"
CHROMA_PATH = ROOT / "chroma"
COLLECTION_NAME = "nutrition_db"


def _number(value: str, unit: str) -> float:
    try:
        return float(value.replace(unit, "").strip())
    except (AttributeError, ValueError):
        return 0.0


def prepare_nutrition_documents(csv_path: Path = CSV_PATH) -> dict:
    """Convert the nutrition CSV into ChromaDB-ready documents, metadata and ids."""
    documents, metadatas, ids = [], [], []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for index, row in enumerate(csv.DictReader(f)):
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
