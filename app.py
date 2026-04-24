import streamlit as st
import pandas as pd
import os
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

st.title("📊 Application d'analyse des habitudes d'étude")

# ------------------ FORMULAIRE ------------------
st.subheader("📝 Entrer vos données")

heures = st.number_input("Heures d'étude par jour", min_value=0.0)
telephone = st.number_input("Temps sur téléphone (heures)", min_value=0.0)
sommeil = st.number_input("Heures de sommeil", min_value=0.0)
moyenne = st.number_input("Moyenne obtenue", min_value=0.0)

file = "data.csv"

# ------------------ ENREGISTREMENT ------------------
if st.button("Enregistrer"):
    data = pd.DataFrame({
        "heures": [heures],
        "telephone": [telephone],
        "sommeil": [sommeil],
        "moyenne": [moyenne]
    })

    if os.path.exists(file):
        data.to_csv(file, mode='a', header=False, index=False)
    else:
        data.to_csv(file, index=False)

    st.success("✅ Données enregistrées")

# ------------------ ANALYSE ------------------
if os.path.exists(file):
    df = pd.read_csv(file)

    st.subheader("📋 Données collectées")
    st.write(df)

    st.subheader("📊 Statistiques descriptives")
    st.write(df.describe())

    st.subheader("📈 Graphiques des données")
    st.line_chart(df)

    # ------------------ RÉGRESSION SIMPLE ------------------
    if len(df) > 1:
        X_simple = df[["heures"]]
        y = df["moyenne"]

        model_simple = LinearRegression()
        model_simple.fit(X_simple, y)

        y_pred = model_simple.predict(X_simple)

        st.subheader("📉 Régression linéaire simple (Heures vs Moyenne)")

        fig, ax = plt.subplots()
        ax.scatter(df["heures"], y)
        ax.plot(df["heures"], y_pred)
        ax.set_xlabel("Heures d'étude")
        ax.set_ylabel("Moyenne")

        st.pyplot(fig)

    # ------------------ RÉGRESSION MULTIPLE ------------------
    if len(df) > 1:
        X_multi = df[["heures", "telephone", "sommeil"]]
        y = df["moyenne"]

        model_multi = LinearRegression()
        model_multi.fit(X_multi, y)

        prediction = model_multi.predict([[heures, telephone, sommeil]])

        st.subheader("🎯 Régression multiple (Prédiction de la moyenne)")
        st.write("Moyenne estimée :", prediction[0])

    # ------------------ CLASSIFICATION SUPERVISÉE ------------------
    if len(df) > 3:
        df["niveau"] = df["moyenne"].apply(lambda x: "Bon" if x >= 10 else "Faible")

        X = df[["heures", "telephone", "sommeil"]]
        y_class = df["niveau"]

        model_clf = DecisionTreeClassifier()
        model_clf.fit(X, y_class)

        prediction_clf = model_clf.predict([[heures, telephone, sommeil]])

        st.subheader("🏷️ Classification supervisée")
        st.write("Niveau prédit :", prediction_clf[0])

    # ------------------ RÉDUCTION DE DIMENSION (PCA) ------------------
    if len(df) > 2:
        X = df[["heures", "telephone", "sommeil"]]

        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X)

        st.subheader("📉 Réduction de dimension (PCA)")
        st.write("Projection des données :")
        st.write(X_pca)

    # ------------------ CLASSIFICATION NON SUPERVISÉE (K-MEANS) ------------------
    if len(df) > 2:
        X = df[["heures", "telephone", "sommeil"]]

        kmeans = KMeans(n_clusters=2, random_state=0)
        clusters = kmeans.fit_predict(X)

        df["cluster"] = clusters

        st.subheader("🔍 Classification non supervisée (K-Means)")
        st.write("Groupes d'étudiants :")
        st.write(df)
