# Data

### `calories.csv`
- **Source:** [Calories in Food Items per 100 grams](https://www.kaggle.com/datasets/kkhandekar/calories-in-food-items-per-100-grams) (Kaggle), the same file used in the course repo
- **License:** CC0 Public Domain
- **Content:** 2,225 food items with category, calories and kilojoules per 100 g

`rag_setup/create_chroma_db.py` turns this file into the ChromaDB vector store in `chroma/`, which the Calorie Agent's `calorie_lookup_tool` searches (RAG).
