import streamlit as st
import pandas as pd 
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

@st.cache_data
def load_data():
    iris = load_iris()
    df = pd.DataFrame(iris.data,columns=iris.feature_names)
    df['Species'] = iris.target
    return df,iris.target_names

df,target_names = load_data()

st.title("Hania's ML Prediction Table")
if st.checkbox("Show Iris Dataset"):
    st.dataframe(df)

username = st.text_input("Enter your name")
if username:
    st.write(f"Welcome, {username}! Let's explore the iris dataset")

st.sidebar.header("Input Flower Features")
sepal_length = st.sidebar.slider("Sepal Length", float(df['sepal length (cm)'].min()),float(df['sepal length (cm)'].max()))

sepal_width = st.sidebar.slider("Sepal Width", float(df['sepal width (cm)'].min()),float(df['sepal width (cm)'].max()))

petal_length = st.sidebar.slider("Petal Length", float(df['petal length (cm)'].min()),float(df['petal length (cm)'].max()))

petal_width = st.sidebar.slider("Petal Width", float(df['petal width (cm)'].min()),float(df['petal width (cm)'].max()))

model_choice =  st.radio("Choose calssifiaction model:",["Random Forest","Decision Tree"])

x = df.iloc[:,:-1]
y = df["Species"]

if model_choice == "Random Forest":
    model = RandomForestClassifier()
else:
    model = DecisionTreeClassifier()
model.fit(x,y)

input_data = [[sepal_length,sepal_width,petal_length,petal_width]]

prediction = model.predict(input_data)
st.write("The Flower specie is:", target_names[prediction[0]])

st.subheader("Sepal Length Distribution")
st.bar_chart(df["sepal length (cm)"])