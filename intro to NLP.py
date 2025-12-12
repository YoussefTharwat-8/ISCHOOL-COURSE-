
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer

nltk.download('stopwords')

# Sample text data
documents = ["Natural Language Processing is amazing!","NLP allows computers to understand human language.","Feature engineering is an important step in NLP."]

# Tokenizatio
tokenized_docs = [word_tokenize(doc.lower()) for doc in documents]

# 2. Stopword removal
stop_words = set(stopwords.words('english'))
cleaned_docs = [[word for word in doc if word.isalpha() and word not in stop_words] for doc in tokenized_docs]

print("Tokenized & Cleaned Documents:")
for doc in cleaned_docs:
    print(doc)


cleaned_sentences = [" ".join(doc) for doc in cleaned_docs]
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(cleaned_sentences)

print(" Feature Names :", vectorizer.get_feature_names_out())
print("Feature Vectors: ", X.toarray())
