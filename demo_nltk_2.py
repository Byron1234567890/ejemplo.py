import nltk
from nltk.tokenize import word_tokenize
from nltk.probability import FreqDist
from nltk.corpus import stopwords
import string

# Descargar recursos necesarios (solo primera vez)
nltk.download('punkt')
nltk.download('stopwords')

def analizar_texto_basico(texto):
    # Tokenizar el texto
    tokens = word_tokenize(texto.lower())
    
    # Filtrar stopwords y puntuación
    stop_words = set(stopwords.words('spanish') + list(string.punctuation))
    palabras_filtradas = [palabra for palabra in tokens if palabra not in stop_words and palabra.isalpha()]
    
    # Contar frecuencia
    fdist = FreqDist(palabras_filtradas)
    
    # Mostrar las 10 palabras más comunes
    print("10 palabras más frecuentes:")
    for palabra, frecuencia in fdist.most_common(10):
        print(f"'{palabra}': {frecuencia} veces")
    
    return fdist

# Texto de ejemplo
texto_ejemplo = """
El machine learning es una rama de la inteligencia artificial. 
El aprendizaje automático se basa en algoritmos que pueden aprender de los datos.
Los datos son fundamentales para el machine learning y la inteligencia artificial.
"""

resultado = analizar_texto_basico(texto_ejemplo)