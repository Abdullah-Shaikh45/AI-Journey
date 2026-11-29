from sentence_transformers import SentenceTransformer, util

# 1. Load a lightweight, free AI model
model = SentenceTransformer('all-MiniLM-L6-v2')

# 2. Define your words
words = ["king", "queen", "apple"]

# 3. Convert the words into vectors (embeddings)
vectors = model.encode(words)
print(vectors)

# 4. Calculate the similarities between them
sim_king_queen = util.cos_sim(vectors[0], vectors[1]).item()
sim_king_apple = util.cos_sim(vectors[0], vectors[2]).item()

print(f"Similarity between 'king' and 'queen': {sim_king_queen:.4f}")
print(f"Similarity between 'king' and 'apple': {sim_king_apple:.4f}")
