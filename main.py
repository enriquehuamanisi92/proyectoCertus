import pandas as  pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix , classification_report


# Cargar datos

titanic_data = pd.read_csv('titanic.csv' , usecols= ['Survived' , 'Pclass', 'Sex', 'Age'])

#print(titanic_data.head())


# Preprocesamiento
# Convertir Age en una variable categorica numerica
titanic_data.loc[titanic_data.Age <= 18, 'Age2'] = 2
titanic_data.loc[titanic_data.Age > 18, 'Age2'] = 1

## convertir el Sex a numerico
titanic_data.loc[titanic_data.Sex  == 'male', 'Sex2'] = 2
titanic_data.loc[titanic_data.Sex  == 'female', 'Sex2'] = 1

#print(titanic_data.head())

titanic_data.drop(['Age', 'Sex'] , axis = 1 , inplace = True)

# Eliminar filas con valores nulos
titanic_data.dropna(inplace=True)

# SEPARAR LAS VARIABLES DEPENDIENTE E INDEPENDIENTE
y_data = titanic_data['Survived']
x_data = titanic_data.drop('Survived', axis = 1)


# Divir en entramiento y prueba

x_training , x_test, y_training , y_test = train_test_split(x_data , y_data , test_size = 0.2 , random_state = 42)

#Crear y entrenar el modelo

modelo = DecisionTreeClassifier(random_state=42)
modelo.fit(x_training, y_training)

# Realizar predicciones
y_pred = modelo.predict(x_test)

#Mostrar predicciones
print("Prediccioens realizadas")
print(y_pred)

#  Comprar valores reales  vs predichos
resultado = pd.DataFrame({'Valor_real' : y_test.values,
                          'Valor_Predicho' : y_pred})

print ("\n Comparacion real vs predichos:")
print(resultado)

#Evaluacion del modelo
print("\n Exactitud del modelo")
print( accuracy_score(y_test,y_pred))

print("\nMatriz de confusión:")
print(confusion_matrix(y_test,y_pred))
print("\nReporte de claisificacion:")
print(classification_report(y_test,y_pred))


# 10. Predicción manual de un nuevo pasajero
# Ejemplo:
# Pclass = 3
# Sex2 = 2 (male)
# Age2 = 1 (mayor de 18)

nuevo_pasajero = pd.DataFrame({
    'Pclass': [3],
    'Age2': [2],
    'Sex2': [2]
})

prediccion_nueva = modelo.predict(nuevo_pasajero)

print("\nPredicción para nuevo pasajero:")
if prediccion_nueva[0] == 1:
    print("Sobrevive")
else:
    print("No sobrevive")













