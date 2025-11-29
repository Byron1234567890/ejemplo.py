import requests
from bs4 import BeautifulSoup

import nltk
nltk.download('punkt')
nltk.download('punkt_tab') 

import collections
import re

sentence = """At eight o'clock on Thursday morning Arthur didn't feel very good."""
tokens = nltk.word_tokenize(sentence, language = 'english')
print(tokens)

print(f'Cantidad de palabras: {len(tokens)}')

try:

    url = "https://talentotech2.com.co/"

    response = requests.get(url)
    response.raise_for_status()  # Lanza un error para códigos de estado HTTP incorrectos
    soup = BeautifulSoup(response.text, 'html.parser')

    #print(soup)


    #  Encontrar todos los elementos <p> (parrafos de html)
    # El método find_all() es el más común para buscar todas las ocurrencias de una etiqueta.
    parrafos = soup.find_all('p')

    #print(parrafos)

    # Extraer el texto de cada elemento <p> y devolverlo en una lista
    parrafos_texto = [parrafo.get_text() for parrafo in parrafos]

    #print(parrafos_texto)
    separador = " "
    todasLasPalabrasJuntas = separador.join(parrafos_texto)

    print(todasLasPalabrasJuntas)

    todasLasPalabrasJuntasTokenizadas = nltk.word_tokenize(todasLasPalabrasJuntas, language = 'spanish')
    print(todasLasPalabrasJuntasTokenizadas)

    print(f'La cantidad de palabras tokenizadas extraidas de todos los parafos del sitio web ingresado son: {len(todasLasPalabrasJuntasTokenizadas)}')

except:
    print("ocurrió algo inesperado durante la ejecucuón")

