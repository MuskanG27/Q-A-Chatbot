from transformers import pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

# -------------------------
# 1️⃣ Load your documents
# -------------------------
documents = [
    "India's capital is New Delhi.",
    "We live on Earth, a planet in the Solar System.",
    "Machine learning is a field of artificial intelligence.",
    "Python is a high-level, interpreted programming language."
]

# -------------------------
# 2️⃣ Create a simple retrieval system
# -------------------------
vectorizer = TfidfVectorizer()
doc_vectors = vectorizer.fit_transform(documents)

def retrieve_best_doc(question: str, top_n: int = 1):
    q_vec = vectorizer.transform([question])
    scores = np.dot(doc_vectors, q_vec.T).toarray().squeeze()
    top_indices = np.argsort(scores)[::-1][:top_n]
    # Only return if score is non-zero (some relevance)
    return [(documents[i], scores[i]) for i in top_indices if scores[i] > 0]

# -------------------------
# 3️⃣ Load Q&A model (local cache recommended)
# -------------------------
print("Loading model. This may take a few seconds...")
qa_pipeline = pipeline("question-answering", model="distilbert-base-uncased-distilled-squad")  # CPU friendly
print("Model loaded!")

# -------------------------
# 4️⃣ Chat loop
# -------------------------
print("Q&A Chatbot is ready! Type 'exit' or 'quit' to stop.\n")

while True:
    question = input("Ask a question: ").strip()
    if question.lower() in ["exit", "quit"]:
        break

    best_docs = retrieve_best_doc(question)
    if not best_docs:
        print("Answer: Sorry, I don't know the answer.\n")
        continue

    # Use the top relevant document
    context, score = best_docs[0]
    answer = qa_pipeline(question=question, context=context)["answer"]
    print(f"Answer: {answer}\n")
