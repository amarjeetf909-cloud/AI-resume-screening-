import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class CustomerSupportBot:

    def __init__(self, csv_path="faq.csv"):

        self.data = pd.read_csv(csv_path)

        self.questions = self.data["Question"].tolist()

        self.answers = self.data["Answer"].tolist()

        self.model = SentenceTransformer("all-MiniLM-L6-v2")

        self.embeddings = self.model.encode(
            self.questions,
            convert_to_tensor=False
        )

    def get_response(self, user_query):

        query_embedding = self.model.encode(
            [user_query],
            convert_to_tensor=False
        )

        similarity = cosine_similarity(
            query_embedding,
            self.embeddings
        )[0]

        best_index = similarity.argmax()

        confidence = similarity[best_index]

        if confidence < 0.45:

            return (
                "Sorry, I couldn't understand your question. Please contact customer support.",
                confidence
            )

        return (
            self.answers[best_index],
            confidence
        )