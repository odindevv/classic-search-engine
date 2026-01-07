from stopwords import sw
import re
import math
from utils import cosine_similarity

class Model:
    def __init__(self, corpus):
        self.corpus = corpus
        self.docs_formatted = []
        self.vocabulary = []
        self.docs_frecuency = {}
        self.bow = {}
        self.tfidf_matriz = []
        self.idfs = []
        self.docs_total = None

        self._build_model()

    def _build_model(self):
        if not self.corpus or all(not doc or ("text" in doc and not doc["text"]) for doc in self.corpus):
            raise ValueError("Corpus is empty or documents have no text. Please provide valid documents.")
        
        self._tokenization()
        self._create_vocabulary()
        self._create_doc_frecuency()
        self._create_bow()
        self._create_idfs()
        self._create_tfidf()
    
    def _tokenization(self):
        for doc in self.corpus:
            doc_text = doc["text"]
            doc_id = doc["id"]
            tokens = re.findall(r"\b\w+\b", doc_text.lower().strip())
            tokens = [token for token in tokens if token not in sw]
            self.docs_formatted.append({"id": doc_id, "text": " ".join(tokens)})
        if all(not doc["text"] for doc in self.docs_formatted): raise ValueError("All documents are empty after tokenization and stopword removal. Corpus has no valid words.")

    def _create_vocabulary(self):
        self.vocabulary = sorted(set(word for doc in self.docs_formatted for word in doc["text"].split(" ")))


    def _create_doc_frecuency(self):
        for doc in self.docs_formatted:
            for word in set(doc["text"].split()):
                self.docs_frecuency[word] = self.docs_frecuency.get(word, 0) + 1
    
    def _create_bow(self):
        for index, doc in enumerate(self.docs_formatted):
            vector = []
            words = doc["text"].split(" ")
            for v in self.vocabulary:
                vector.append(words.count(v) / len(words) if len(words) > 0 else 0)
            self.bow[index] = vector

    
    def _create_idfs(self):
        self.docs_total = len(self.docs_formatted)
        for word in self.vocabulary:
            df = self.docs_frecuency[word]
            self.idfs.append(math.log((self.docs_total + 1) / (df + 1)))
    
    def _create_tfidf(self):
        self.tfidf_matriz = {index: vector[:] for index, vector in self.bow.items()}
        for tf_vector in self.tfidf_matriz.values():
            for j in range(len(self.vocabulary)):
                tf_vector[j] = round(tf_vector[j] * self.idfs[j], 4)

    def _transform(self, query):
        query_tokens = re.findall(r'\b\w+\b', query.lower().strip())
        query_tokens = [token for token in query_tokens if token in self.vocabulary and token not in sw]

        query_vector = []
        
        for i, word in enumerate(self.vocabulary):
            tf = query_tokens.count(word) / len(query_tokens) if len(query_tokens) > 0 else 0
            query_vector.append(round(tf * self.idfs[i], 4))

        return query_vector
    
    def query_search(self, query, k):
        query = self._transform(query)
        tp_k = []
        resultados = {}

        for index, value in self.tfidf_matriz.items():
            similiraty = cosine_similarity(query, value)
            if similiraty > 0:
                resultados[index] = similiraty
            
        resultados = sorted(resultados.items(), key=lambda item: item[1], reverse=True)
        tp_k = [self.docs_formatted[id] for id, _ in resultados[:k]]
        return tp_k

