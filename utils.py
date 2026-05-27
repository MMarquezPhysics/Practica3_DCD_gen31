import pickle
from re import sub
from spacy import load

from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model, load_model

import unicodedata
import nltk
from nltk.corpus import stopwords
nltk.download('stopwords', quiet=True)
STOPWORDS_ES = set(stopwords.words('spanish'))

nlp = load("es_core_news_sm", disable=["tok2vec", "tagger", "parser", "ner", "morphologizer"])

def load_models():
    try:
        sentiment_model = load_model('sentiment_model.keras')
        with open('cluster_model.pickle', 'rb') as f:
            cluster_model = pickle.load(f)
        return sentiment_model, cluster_model
    except Exception as e:
        raise Exception(f"Error al cargar los modelos: {str(e)}")

def preprocessing(df, palabras_comunes, tokenizer, mapa_lemas):
    df['text_cl'] = df['tweet_text'].apply(clean_text_spanish, args=(palabras_comunes,))
    df['text_cl'] = [lematizar_rapido(tweet, nlp, mapa_lemas) for tweet in df['text_cl']]
    X = tokenizer.texts_to_sequences(df['text_cl'].astype(str).fillna('').values)
    X = pad_sequences(X, maxlen=24, padding='pre')
    return X

def extract_embeddings(sentiment_model, X):
    extractor_gru = Model(
        inputs=sentiment_model.layers[0].input, 
        outputs=sentiment_model.layers[1].output
        )
    tweet_embedding = extractor_gru.predict(X, verbose=0)
    return tweet_embedding

def clean_text_spanish(text, other_stopwords=[]):
    text = str(text)
    text = sub(r'https?://\S+|www\.\S+', '', text)
    text = sub(r'@\w+', '', text)
    text = sub(r'#', '', text)
    text = unicodedata.normalize('NFD', text)
    text = "".join([c for c in text if unicodedata.category(c) != 'Mn'])
    text = text.lower()
    text = sub(r'[^a-zñ ]', '', text)
    text = sub(r'\s+', ' ', text).strip()
    text = ' '.join([w for w in text.split() if w not in STOPWORDS_ES.union(set(other_stopwords))])
    return text

def load_other_stopwords():
    try:
        with open('palabras_comunes.txt', 'r', encoding='utf-8') as f:
            palabras_comunes = [line.strip() for line in f]
        return palabras_comunes
    except Exception as e:
        raise Exception(f"Error al cargar las palabras comunes: {str(e)}")
    
def load_tokenizer():
    try:
        with open('tokenizer.pickle', 'rb') as handle:
            tokenizer = pickle.load(handle)
        return tokenizer
    except Exception as e:
        raise Exception(f"Error al cargar el tokenizador: {str(e)}")
    
def load_mapa_lemas():
    try:
        with open('mapa_lemas.pickle', 'rb') as handle:
            mapa_lemas = pickle.load(handle)
        return mapa_lemas
    except Exception as e:
        raise Exception(f"Error al cargar el mapa de lemas: {str(e)}")
    
def load_classes():
    try:
        with open('diccionario_clases.pickle', 'rb') as handle:
            diccionario_clases = pickle.load(handle)
        return diccionario_clases
    except Exception as e:
        raise Exception(f"Error al cargar el diccionario de clases: {str(e)}")
    
def load_misc():
    palabras_comunes = load_other_stopwords()
    tokenizer = load_tokenizer()
    mapa_lemas = load_mapa_lemas()
    diccionario_clases = load_classes()
    return palabras_comunes, tokenizer, mapa_lemas, diccionario_clases

def lematizar_rapido(texto, nlp_model, mapa_lemas):
    palabras = texto.split()
    texto_lematizado = []
    
    for pal in palabras:
        if pal in mapa_lemas:
            texto_lematizado.append(mapa_lemas[pal])
        else:
            doc = nlp_model(pal)
            lemma = doc[0].lemma_ if len(doc) > 0 else pal
            mapa_lemas[pal] = lemma
            texto_lematizado.append(lemma)
    return " ".join(texto_lematizado)

def sentiment_dict(diccionario_clases, prediction_sentiment_array):
    return {diccionario_clases[clase]: proba for clase, proba in zip(diccionario_clases, prediction_sentiment_array)}

def cluster_to_name(cluster_id):
    if cluster_id == 0:
        return "Seguidores de partidos"
    elif cluster_id == 1:
        return "Seguidores de equipos / jugadores"
    elif cluster_id == 2:
        return "Seguidores de la Premier League"
    else:
        raise ValueError(f"ID de cluster desconocido: {cluster_id}")