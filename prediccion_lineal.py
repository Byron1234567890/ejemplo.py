# machien learning o aprendizaje de maquina
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

#importamos numpy
import numpy as np

#datos de prueba de meses vs gastos
X = np.array([1,2,3,4,5,6,7,8,9,10]).reshape(-1,1)
y = np.array([30,32,35,37,40,42,45,47,50,52])

# 1.dividamos los datos en entrenamiento(80%) y prueba(20%)
X_train,X_test,y_train,y_test = train_test_split(X,y, test_size=0.2, random_state=42)

# 2.entrenamos el modelo
modelo = LinearRegression()

modelo.fit(X_train,y_train)

# 3.evaluamos el modelo
y_pred = modelo.predict(X_test)

print(f"MSE (Mean Square error)-- error cuadratico medio: {mean_squared_error(y_test,y_pred)}")

# 4. nueva predicción
prediccion = modelo.predict([[1]])

print(f"El valor de la prediccion es: {prediccion[0]}")