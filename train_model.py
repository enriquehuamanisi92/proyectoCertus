import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Cargar datos
titanic_data = pd.read_csv("titanic.csv", usecols=["Survived", "Pclass", "Sex", "Age"])

# Preprocesamiento
titanic_data.loc[titanic_data.Age <= 18, 'Age2'] = 2
titanic_data.loc[titanic_data.Age > 18, 'Age2'] = 1

titanic_data.loc[titanic_data.Sex == 'male', 'Sex2'] = 2
titanic_data.loc[titanic_data.Sex == 'female', 'Sex2'] = 1

titanic_data.drop(['Age', 'Sex'], axis=1, inplace=True)
titanic_data.dropna(inplace=True)

# Separar variables
y_data = titanic_data['Survived']
x_data = titanic_data.drop('Survived', axis=1)

# División
x_training, x_test, y_training, y_test = train_test_split(
    x_data, y_data, test_size=0.2, random_state=42
)

# Modelo
modelo = DecisionTreeClassifier(random_state=42)
modelo.fit(x_training, y_training)

# Evaluación rápida
y_pred = modelo.predict(x_test)
acc = accuracy_score(y_test, y_pred)
print("Exactitud del modelo:", acc)

# Guardar modelo y columnas
with open("modelo_titanic.pkl", "wb") as f:
    pickle.dump(modelo, f)

with open("columnas.pkl", "wb") as f:
    pickle.dump(list(x_data.columns), f)

print("Modelo guardado correctamente.")