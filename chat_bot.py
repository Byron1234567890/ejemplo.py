"""
Modelo Naive Bayes (Clasificador de Texto)

Naive Bayes es un modelo probabilístico basado en el teorema de Bayes. 
Se usa mucho en clasificación de texto porque es sencillo y eficiente.

La idea principal:
- Calcula la probabilidad de que un texto pertenezca a una clase (intención) 
  en función de las palabras que contiene.
- Se asume (de ahí el "Naive" o ingenuo) que todas las palabras son independientes entre sí.
- El clasificador elige la clase con mayor probabilidad posterior.

Fórmula general del Teorema de Bayes:
    P(Clase | Palabras) = ( P(Palabras | Clase) * P(Clase) ) / P(Palabras)
"""

#Importamos los librerias para vectorizar y para predecir con naive_bayes
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB


#1.cargar una data de entrenamiento pequeña(Pregunta->Intención)
data = {
  'saludo': ['hola','buenos días','que tal'],
  'despedida':['adiós','hasta luego','chao','bye']
  'agradecimiento':['gracias','muchas gracias','te lo agradezco']
}

#2. Generar un dataset para entrenamiento
x=[]
y=[]

#Separamos la variables independientes de la dependiente
for intent, frases in data.items():
  for f in frases:
    x.append(f)
    y.append(intent)
    
#Vectorizador de texto
vectorizer = CountVectorizer()
#3.Transformamos la data en una matriz de 0 y 1 donde las filas son las frases y las columnas las palabras
x_vec = vectorizer.fit_transform(x)

#4. Entrenamos el modelo nave bayes
clpred = MultinomialNB()

clpred.fit(x_vec,y)

#5. creamos un diccionario con las respuestas del bot
respuestas = {
  'saludo': 'Todo bien gracias',
  'despedida': 'Hasta luego que estes bien',
  'agradecimiento': 'Con mucho gusto',
  'info': 'Soy un asistente útil'
  
}


#7. creamos un ciclo para el chatbot
while True:
  entrada_usuario=input("Tu: ")
  if entrada_usuario.lower()=='salir':
    break
  #8. Tranformamos la entrada del usuario en una matriz numérica donde las filas son 
  #las frase de entrenamiento y las columnas las palabras de la entrada del usuario
  entrada_usuario_vec = vectorizer.transform([entrada_usuario])
  
  #9 hacemos la predicción
  pred = clpred.predict(entrada_usuario_vec)
  
  
  #10 Respuesta
  print(f"Chatbot: {respuestas.get(pred[0],"Lo siento no entendí")}")
  



