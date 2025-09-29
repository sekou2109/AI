'''
ING 3, IA, Semaine B

(Voir la sortie du programme)

Conclusion :
Nous avons testé différentes combinaisons entre les méthodes de représentation du
texte (Bag of Words et TF-IDF) et les modèles de classification (Naive Bayes et Régression Logistique).
Dans l’ensemble, les résultats obtenus sont supérieurs à 80% sur les différentes métriques,
y compris l’accuracy. Cependant, le meilleur modèle est la Régression Logistique
associée à TF-IDF, qui obtient les performances les plus élevées et les plus équilibrées (+83%).
Nous avons travaillé sur les Amazon reviews

Réalisé par :
- Hadj Rabearimanana
- Nezar El Medkour
- Sékou Bah
- Zaynab Merimi
'''

import kagglehub
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import pandas as pd
import os
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer



# Téléchargement des ressources
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('wordnet', quiet=True) # Download wordnet resource

# Initialize the lemmatizer
lemmatizer = WordNetLemmatizer()

# Télechargement du dataset
path = kagglehub.dataset_download("kritanjalijain/amazon-reviews")

# fichiers du dataset
print(os.listdir(path))

# Récupération des fichiers
train_df = pd.read_csv(os.path.join(path, "train.csv"), header=None)
test_df = pd.read_csv(os.path.join(path,"test.csv"), header=None)

train_df.columns = ["label", "title", "content"]
test_df.columns = ["label", "title", "content"]


# Map : 0 : avis négatig et 1 : avis positif
train_df["label"] = train_df["label"].map({1:0, 2:1})
test_df["label"] = test_df["label"].map({1:0, 2:1})


print(train_df.head())
print(train_df.columns)

## Réduction des dataset à 10 000 lignes

train = train_df.sample(n=10000, random_state=21)
test = test_df.sample(n=10000, random_state=21)

###############################################################################

#PRETRAITEMENT

stop_words = set(stopwords.words('english'))

def pretraitement(text):

  # mettre le texte en minuscule
  text_lower = text.lower()

  #retrait de la ponctuation et des chiffres
  text_clean = re.sub(r'[^a-z\s]', '', text_lower)

  # Retrait des espaces multiples, ainsi qu'au début et à la fin avec strip
  text_normalized = re.sub(r'\s+', ' ', text_clean).strip()

  # tokenisation

  tokens = word_tokenize(text_normalized, language='english')

  # Filtrage
  filtered_tokens = [word for word in tokens if word not in stop_words]

  # Lemmatisation
  lemmatized_tokens = [lemmatizer.lemmatize(token) for token in filtered_tokens]

  #Etant donnée que BoW et TD-IDF prennent des phrases et non des tokens,
  #on rassemble les tokens
  return ' '.join(lemmatized_tokens)

train['tokens'] = train['content'].apply(pretraitement)

print(train.head())

##############################################################################
# REPRESENTATION

# Création d'une colonne ayant le texte nettoyé
train['clean_text'] = train['content'].apply(pretraitement)
test['clean_text'] = test['content'].apply(pretraitement)

#BAG OF WORD

# ### 2. Créer & entraîner le CountVectorizer ---
vectorizer_bow = CountVectorizer(max_features=10000)
x_train_bow = vectorizer_bow.fit_transform(train['clean_text'])
x_test_bow  = vectorizer_bow.transform(test['clean_text'])
y_train_bow = train['label'].values
y_test_bow  = test['label'].values


#TF-IDF

# creation du vectoriseur, max_features limite le nombre de mots
# appris à 10 000
vectorizer_tfidf= TfidfVectorizer(max_features=10000)

#fit_transform apprend le vocabulaire et transforme les textes en vecteur
x_train_tfidf = vectorizer_tfidf.fit_transform(train['clean_text'])

# transform -> transforme les textes en vecteur. Cependant, x_test à les mêmes
#colonnes que x_train. Donc les nouveaux mots dans test sont ignorés
x_test_tfidf = vectorizer_tfidf.transform(test['clean_text'])

#On définit ici la variable cible : 0 : commentaire négatif | 1 : positif
y_train_tfidf = train['label'].values
y_test_tfidf = test['label'].values


################################################################################
#MODELE

#NAIVE BAYES : BoW

# Création d'une instance du modèle Naive Bayes
naive_bayes_bow = MultinomialNB()

#Apprentissage
naive_bayes_bow.fit(x_train_bow, y_train_bow)

y_pred_bow_nb = naive_bayes_bow.predict(x_test_bow)

# Métrique
accuracy_bow_nb = accuracy_score(y_test_bow, y_pred_bow_nb)
print("Naive Bayes Accuraracy (nb_BoW): ", accuracy_bow_nb)
print("Voici un rapport de classification (nb_BoW):")
print(classification_report(y_test_bow, y_pred_bow_nb))
print("Voici la matrice de confusion (nb_BoW):")
print(confusion_matrix(y_test_bow, y_pred_bow_nb))


# Naive Bayes : TF-IDF

naive_bayes_tfidf = MultinomialNB()
naive_bayes_tfidf.fit(x_train_tfidf, y_train_tfidf)

y_pred_tfidf_nb = naive_bayes_tfidf.predict(x_test_tfidf)

accuracy_tfidf_nb = accuracy_score(y_test_tfidf, y_pred_tfidf_nb)
print("Naive Bayes Accuraracy (nb_TD-IDF): ", accuracy_tfidf_nb)
print("Voici un rapport de classification (nb_TD-IDF):")
print(classification_report(y_test_tfidf, y_pred_tfidf_nb))
print("Voici la matrice de confusion (nb_TD-IDF):")
print(confusion_matrix(y_test_tfidf, y_pred_tfidf_nb))


# Régression logistique : BoW

regression_logistique_bow = LogisticRegression()
regression_logistique_bow.fit(x_train_bow, y_train_bow)
y_pred_bow_lr = regression_logistique_bow.predict(x_test_bow)

accuracy_bow_lr = accuracy_score(y_test_bow, y_pred_bow_lr)
print("Logistic Regression Accuraracy ((lr_BoW)): ", accuracy_bow_lr)
print("Voici un rapport de classification (lr_BoW):")
print(classification_report(y_test_bow, y_pred_bow_lr))
print("Voici la matrice de confusion ((lr_BoW)):")
print(confusion_matrix(y_test_bow, y_pred_bow_lr))

# Régression logistique : TF-IDF

regression_logistique_tfidf = LogisticRegression()
regression_logistique_tfidf.fit(x_train_tfidf, y_train_tfidf)
y_pred_tfidf_lr = regression_logistique_tfidf.predict(x_test_tfidf)

accuracy_tfidf_lr = accuracy_score(y_test_tfidf, y_pred_tfidf_lr)
print("Logistic regression Accuracy (lr_TF-IDF): ", accuracy_tfidf_lr)
print("Voici un rapport de classidication ")
print(classification_report(y_test_tfidf, y_pred_tfidf_lr))
print("Voici la matrice de confusion (lr_TF-IDF):")
print(confusion_matrix(y_test_tfidf, y_pred_tfidf_lr))
