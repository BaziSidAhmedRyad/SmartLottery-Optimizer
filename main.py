#!/usr/bin/env python
# coding: utf-8

# In[11]:


import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor ,  GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

# Chargement des données (exemple)
data = {
    'id_employe': range(1, 101),
    'anciennete': np.random.randint(1, 20, 100),
    'nb_victoires': np.random.randint(0, 5, 100),
    'nb_suppleances': np.random.randint(0, 10, 100),
    'temps_depuis_derniere_victoire': np.random.randint(0, 24, 100),
    'nb_victoires_departement': np.random.randint(0, 15, 100),
    'departement': np.random.choice(['A', 'B', 'C', 'D'], 100)
}

df = pd.DataFrame(data)

# Création du score de mérite (variable cible y)
def calculer_score_merite(row):
    score = 0
    
    # Bonus pour ancienneté (max 30 points)
    score += min(row['anciennete'] * 2, 30)
    
    # Pénalité pour nombreuses victoires (pour équité)
    score -= row['nb_victoires'] * 8
    
    # Bonus pour suppléances (reconnaissance)
    score += row['nb_suppleances'] * 3
    
    # Bonus si longtemps sans victoire (max 25 points)
    if row['temps_depuis_derniere_victoire'] > 12:
        score += 25
    elif row['temps_depuis_derniere_victoire'] > 6:
        score += 15
    else:
        score += 5
    
    # Pénalité si département a beaucoup gagné
    score -= min(row['nb_victoires_departement'] * 0.5, 10)
    
    # Score minimum de 10
    return max(score, 10)

# Application du calcul du score
df['score_merite'] = df.apply(calculer_score_merite, axis=1)

print("Distribution du score de mérite :")
print(df['score_merite'].describe())


# In[67]:


# Créer des features plus significatives
# def creer_features_avancees(df):
#     df_features = df.copy()
    
#     # Ratio ancienneté/victoires (équité)
#     df_features['ratio_anciennete_victoires'] = df_features['anciennete'] / (df_features['nb_victoires'] + 1)
    
#     # Période moyenne entre victoires
#     df_features['periode_moyenne_victoires'] = np.where(
#         df_features['nb_victoires'] > 0,
#         df_features['anciennete'] / df_features['nb_victoires'],
#         df_features['anciennete'] * 2  # Bonus si jamais gagné
#     )
    
#     # Score d'équité départementale
#     victoires_par_dept = df_features.groupby('departement')['nb_victoires'].transform('mean')
#     df_features['equite_departement'] = 1 / (victoires_par_dept + 1)
    
#     # Indice de "dû de gagner"
#     df_features['du_de_gagner'] = (
#         df_features['anciennete'] * 0.3 +
#         df_features['nb_suppleances'] * 0.2 +
#         (1 / (df_features['nb_victoires'] + 1)) * 0.5
#     )
    
#     return df_features

# df = creer_features_avancees(df)


# In[101]:


# # Encodage des variables catégorielles
df_encoded = pd.get_dummies(df, columns=['departement'], drop_first=True)

# Sélection des features
features = [col for col in df_encoded.columns if col not in ['id_employe', 'score_merite','departement']]
X = df_encoded[features]
y = df_encoded['score_merite']

print("Features utilisées :", features)
print(f"Shape de X: {X.shape}, Shape de y: {y.shape}")


# In[102]:


from sklearn.model_selection import GridSearchCV
# Division train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)


param_grid = {
    'n_estimators': [100, 150, 200],
    'max_depth': [5, 8, 10, None],
    'min_samples_split': [5, 10, 15],
    'min_samples_leaf': [2, 4, 6],
    'max_features': ['sqrt', 'log2']
}

grid_search = GridSearchCV(
    RandomForestRegressor(random_state=42),
    param_grid,
    cv=5,
    scoring='r2',
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print("Meilleurs paramètres:", grid_search.best_params_)
print("Meilleur score:", grid_search.best_score_)


# In[103]:


# Création et entraînement du modèle
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)

model.fit(X_train, y_train)

# Prédictions
y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)


# In[111]:


from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV

paramgb_grid = {
    'n_estimators': [50, 100, 150],
    'max_depth': [2, 3, 4],
    'learning_rate': [0.05, 0.1, 0.15],
    'subsample': [0.6, 0.7, 0.8],
    'max_features': [0.5, 0.6, 0.7],
    'min_samples_split': [10, 15, 20],
    'min_samples_leaf': [5, 10, 15]
}

# CORRECTION : Utiliser GridSearchCV au lieu de GradientBoostingRegressor directement
gridgb_search = GridSearchCV(
    estimator=GradientBoostingRegressor(random_state=42),  # Modèle Gradient Boosting
    param_grid=paramgb_grid,                               # Grille de paramètres
    scoring='r2',                                          # Métrique
    cv=5,                                                  # Validation croisée
    n_jobs=-1,                                             # Parallélisation
    verbose=2                                              # Affichage détaillé
)

gridgb_search.fit(X_train, y_train)

print("Meilleurs paramètres:", gridgb_search.best_params_)
print("Meilleur score:", gridgb_search.best_score_)


# In[112]:


model_gb = GradientBoostingRegressor(
    n_estimators=150,           # ← Optimal: 150 (augmenté)
    max_depth=4,                # ← Optimal: 4 (légèrement augmenté)
    learning_rate=0.1,          # ← Optimal: 0.1 (identique)
    subsample=0.7,              # ← Optimal: 0.7 (identique)
    max_features=0.5,           # ← Optimal: 0.5 (réduit)
    min_samples_split=10,       # ← Optimal: 10 (moins restrictif)
    min_samples_leaf=5,         # ← Optimal: 5 (moins restrictif)
    validation_fraction=0.1,    # Validation interne
    n_iter_no_change=10,        # Early stopping
    random_state=42
)
model_gb.fit(X_train, y_train)


# In[81]:


try:
    from xgboost import XGBRegressor
    
    model_xgb = XGBRegressor(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_alpha=1.0,          # Régularisation L1
        reg_lambda=1.0,         # Régularisation L2
        random_state=42
    )
    model_xgb.fit(X_train, y_train)
    xgb_available = True
except:
    xgb_available = False
    print("XGBoost non disponible, continuation sans...")


# In[113]:


def evaluer_modele_simple(model, nom, X_train, X_test, y_train, y_test):
    # Prédictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    # Métriques
    r2_train = r2_score(y_train, y_pred_train)
    r2_test = r2_score(y_test, y_pred_test)
    ecart_r2 = r2_train - r2_test
    
    mse_test = mean_squared_error(y_test, y_pred_test)
    
    print(f"\n--- {nom} ---")
    print(f"R² Train: {r2_train:.4f}")
    print(f"R² Test:  {r2_test:.4f}")
    print(f"Écart R²: {ecart_r2:.4f}")
    print(f"MSE Test: {mse_test:.4f}")
    # Diagnostic
    if ecart_r2 < 0.1:
        print("✅ Bonne généralisation")
    elif ecart_r2 < 0.15:
        print("⚠️  Généralisation acceptable")
    else:
        print("❌ Overfitting détecté")
    
    return r2_test, ecart_r2

# Évaluation des deux modèles
r2_rf, ecart_rf = evaluer_modele_simple(model, "RANDOM FOREST", X_train, X_test, y_train, y_test)
r2_gb, ecart_gb = evaluer_modele_simple(model_gb, "GRADIENT BOOSTING", X_train, X_test, y_train, y_test)


# In[115]:


print("\n=== ÉTAPE 5: Sélection du meilleur modèle ===")

if r2_gb > r2_rf and ecart_gb < ecart_rf:
    meilleur_modele = model_gb
    nom_meilleur = "GRADIENT BOOSTING"
    print(f"🎯 Meilleur modèle: {nom_meilleur}")
else:
    meilleur_modele = model_rf
    nom_meilleur = "RANDOM FOREST"
    print(f"🎯 Meilleur modèle: {nom_meilleur}")


# In[116]:


plt.figure(figsize=(10, 6))

# Scores prédits vs réels pour le test set
y_pred_test_final = meilleur_modele.predict(X_test)

plt.subplot(1, 2, 1)
plt.scatter(y_test, y_pred_test_final, alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Scores Réels')
plt.ylabel('Scores Prédits')
plt.title(f'{nom_meilleur} - Prédictions vs Réel')


# In[117]:


from sklearn.model_selection import cross_val_score

# Validation croisée
cv_scores = cross_val_score(meilleur_modele, X, y, cv=5, scoring='r2')
print(f"\n=== VALIDATION CROISÉE (5 folds) ===")
print(f"Scores R²: {cv_scores}")
print(f"R² moyen: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

# Score final global
final_r2 = r2_score(y_test, y_pred_test)
print(f"\n=== SCORE FINAL ===")
print(f"R² final sur le test set: {final_r2:.4f}")

if final_r2 > 0.7:
    print("✅ Modèle performant!")
elif final_r2 > 0.5:
    print("⚠️  Modèle acceptable, peut être amélioré")
else:
    print("❌ Modèle peu performant, revoir les features")


# In[ ]:




