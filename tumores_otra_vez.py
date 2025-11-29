#-- Manipulación de datos
import pandas as pd
import numpy as np



#-- Aprendizaje automático 
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

#-- Evaluación de los modelos 
from sklearn.metrics import accuracy_score



"""
Este proyecto usa el dataset Breast Cancer Wisconsin (Original) de la UCI Machine Learning Repository,
con fines educativos.

Referencia:
Street, W.N., Wolberg, W.H., & Mangasarian, O.L. (1993).
"Nuclear feature extraction for breast tumor diagnosis."
IS&T/SPIE 1993 International Symposium on Electronic Imaging, 1905, 861–870.

url: https://archive.ics.uci.edu/dataset/15/breast+cancer+wisconsin+original
"""

#Leemos  el csv
df_tumores=pd.read_csv('breast-cancer-wisconsin.csv',header=None)


#Asignamos las columnas
df_tumores.columns=['Sample_code_number','Clump_thickness','Uniformity_of_cell_size',
                    'Uniformity_of_cell_shape','Marginal_adhesion','Single_epithelial_cell_size',
                    'Bare_nuclei','Bland_chromatin','Normal_nucleoli','Mitoses','Tipo_tumor']
#Imprimimos las primeras 5 filas
print(df_tumores.head())

#Imprimir cuantos nulos hay en la data
print(df_tumores[df_tumores==np.nan].count())

#Cuenteme cuantos caracteres ? hay en la data
print(df_tumores[df_tumores=='?'].count())


#Remmplaze El valor ? por nan
df_tumores[df_tumores=='?']=np.nan

#Aplicamos el metodo 'ffil' para llenar los valores nulos por el valor anterior
df_tumores=df_tumores.fillna(method='ffill')


#Cuenteme cuantos caracteres ? hay en la data
print(df_tumores[df_tumores=='?'].count())



#Vamos hacer una predicción usando un método de clasificación

#Validamos que todas las columnas sean numéricas
print(df_tumores.info())

#Eliminamos la columna smaple_code_number
df_tumores = df_tumores.drop(["Sample_code_number"], axis = 1)

#Convertir la columna bare_nuclei en numérica
df_tumores['Bare_nuclei'] = pd.to_numeric(df_tumores['Bare_nuclei'])

#Validamos nuevamente el tipo de columnas
print(df_tumores.info())

#1.Separa las variables dependientes de las independientes
y = df_tumores['Tipo_tumor'].values
X = df_tumores.drop('Tipo_tumor', axis = 1).values


#2. Dividimos los datos en entrenamiento y prueba ----30% para test y 70% para entrenamiento
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42)



#3. Entrenamos el modelo
rf = RandomForestClassifier(random_state=0)


rf.fit(X_train, y_train)

#4. Evaluamos el modelo
rf_predict = rf.predict(X_test)


print(f"La preción del modelo de Random Forest es : {accuracy_score(y_test,rf_predict)}")


#Hacer una predicción de prueba
prediccion = rf.predict([[4,8,8,5,4,5,10,4,1]])

#Imprimir la nueva predcción
print(f"La nueva predicción con los datos dados dice que el tumor es: {prediccion[0]}")