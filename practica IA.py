# ============================================================
# ============================================================
# 🔹 SECCIÓN 1: Instalación e Importación de Bibliotecas
# ============================================================

# (Solo ejecutar una vez si no tienes las librerías instaladas)
# !pip install xgboost lightgbm catboost scikit-optimize

# Importaciones básicas
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Librerías de Machine Learning
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.datasets import make_classification
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import RFECV

# Modelos de Boosting
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

# Optimización bayesiana
from skopt import BayesSearchCV
from skopt.space import Integer, Real

# ============================================================
# 🔹 SECCIÓN 2: CREACIÓN Y PREPARACIÓN DEL DATASET DE EJEMPLO
# ============================================================

def crear_dataset_ejemplo():
    """Genera un dataset sintético con variables numéricas y categóricas"""
    X, y = make_classification(
        n_samples=1000,
        n_features=20,
        n_informative=15,
        n_redundant=5,
        n_clusters_per_class=1,
        random_state=42
    )

    feature_names = [f'feature_{i}' for i in range(20)]
    df = pd.DataFrame(X, columns=feature_names)

    # Agregar columnas categóricas simuladas
    df['categoria_1'] = np.random.choice(['A', 'B', 'C'], size=1000)
    df['categoria_2'] = np.random.choice(['X', 'Y'], size=1000)

    # Codificar variables categóricas
    le1, le2 = LabelEncoder(), LabelEncoder()
    df['categoria_1'] = le1.fit_transform(df['categoria_1'])
    df['categoria_2'] = le2.fit_transform(df['categoria_2'])

    return df, y

# Crear dataset
X, y = crear_dataset_ejemplo()

# Dividir datos
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ✅ Reconstruir DataFrames para conservar nombres de columnas
X_train = pd.DataFrame(X_train, columns=X.columns)
X_test = pd.DataFrame(X_test, columns=X.columns)

print(f"Dimensiones - Entrenamiento: {X_train.shape}, Prueba: {X_test.shape}")

# ============================================================
# 🔹 SECCIÓN 3: IMPLEMENTACIÓN DE XGBOOST
# ============================================================

def xgboost_basico(X_train, X_test, y_train, y_test):
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"XGBoost - Precisión básica: {accuracy_score(y_test, y_pred):.4f}")
    return model, y_pred

def xgboost_optimizado(X_train, X_test, y_train, y_test):
    param_grid = {
        'max_depth': [3, 6, 9],
        'learning_rate': [0.01, 0.1, 0.2],
        'n_estimators': [100, 200],
        'subsample': [0.8, 1.0]
    }

    xgb_model = xgb.XGBClassifier(random_state=42)

    grid_search = GridSearchCV(
        estimator=xgb_model,
        param_grid=param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)
    print(f"XGBoost - Precisión optimizada: {accuracy_score(y_test, y_pred):.4f}")
    print(f"Mejores parámetros: {grid_search.best_params_}")
    return grid_search, y_pred

print("\n=== XGBOOST ===")
model_xgb_basic, _ = xgboost_basico(X_train, X_test, y_train, y_test)
model_xgb_opt, _ = xgboost_optimizado(X_train, X_test, y_train, y_test)

# ============================================================
# 🔹 SECCIÓN 4: IMPLEMENTACIÓN DE LIGHTGBM
# ============================================================

def lightgbm_basico(X_train, X_test, y_train, y_test):
    model = lgb.LGBMClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"LightGBM - Precisión básica: {accuracy_score(y_test, y_pred):.4f}")
    return model, y_pred

def lightgbm_optimizado(X_train, X_test, y_train, y_test):
    param_dist = {
        'num_leaves': [31, 50, 100],
        'learning_rate': [0.01, 0.05, 0.1],
        'n_estimators': [100, 200, 300],
        'min_child_samples': [20, 50, 100],
        'subsample': [0.8, 0.9, 1.0]
    }

    lgb_model = lgb.LGBMClassifier(random_state=42)

    random_search = RandomizedSearchCV(
        estimator=lgb_model,
        param_distributions=param_dist,
        n_iter=10,
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
        random_state=42,
        verbose=1
    )

    random_search.fit(X_train, y_train)
    best_model = random_search.best_estimator_
    y_pred = best_model.predict(X_test)
    print(f"LightGBM - Precisión optimizada: {accuracy_score(y_test, y_pred):.4f}")
    print(f"Mejores parámetros: {random_search.best_params_}")
    return random_search, y_pred

print("\n=== LIGHTGBM ===")
model_lgb_basic, _ = lightgbm_basico(X_train, X_test, y_train, y_test)
model_lgb_opt, _ = lightgbm_optimizado(X_train, X_test, y_train, y_test)

# ============================================================
# 🔹 SECCIÓN 5: IMPLEMENTACIÓN DE CATBOOST
# ============================================================

def catboost_basico(X_train, X_test, y_train, y_test):
    categorical_features = ['categoria_1', 'categoria_2']
    model = CatBoostClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        cat_features=categorical_features,
        random_state=42,
        verbose=0
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"CatBoost - Precisión básica: {accuracy_score(y_test, y_pred):.4f}")
    return model, y_pred

def catboost_optimizado(X_train, X_test, y_train, y_test):
    categorical_features = ['categoria_1', 'categoria_2']

    search_spaces = {
        'depth': Integer(4, 8),
        'learning_rate': Real(0.01, 0.2, prior='uniform'),
        'l2_leaf_reg': Integer(1, 9),
        'iterations': Integer(100, 300)
    }

    cb_model = CatBoostClassifier(cat_features=categorical_features, random_state=42, verbose=0)

    bayes_search = BayesSearchCV(
        estimator=cb_model,
        search_spaces=search_spaces,
        n_iter=10,
        cv=3,
        scoring='accuracy',
        n_jobs=-1,
        random_state=42,
        verbose=1
    )

    bayes_search.fit(X_train, y_train)
    best_model = bayes_search.best_estimator_
    y_pred = best_model.predict(X_test)
    print(f"CatBoost - Precisión optimizada: {accuracy_score(y_test, y_pred):.4f}")
    print(f"Mejores parámetros: {bayes_search.best_params_}")
    return bayes_search, y_pred

print("\n=== CATBOOST ===")
model_cb_basic, _ = catboost_basico(X_train, X_test, y_train, y_test)
model_cb_opt, _ = catboost_optimizado(X_train, X_test, y_train, y_test)

# ============================================================
# 🔹 SECCIÓN 6: EVALUACIÓN Y COMPARACIÓN DE MODELOS
# ============================================================

def evaluacion_completa(modelos, nombres, X_test, y_test):
    resultados = []
    for nombre, modelo in zip(nombres, modelos):
        best_model = modelo.best_estimator_ if hasattr(modelo, "best_estimator_") else modelo
        y_pred = best_model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        cv_scores = cross_val_score(best_model, X_train, y_train, cv=5, scoring='accuracy')
        resultados.append({
            'Modelo': nombre,
            'Accuracy': accuracy,
            'CV Mean': cv_scores.mean(),
            'CV Std': cv_scores.std()
        })
        print(f"\n{nombre}:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    return pd.DataFrame(resultados)

modelos = [model_xgb_opt, model_lgb_opt, model_cb_opt]
nombres = ['XGBoost', 'LightGBM', 'CatBoost']

resultados_df = evaluacion_completa(modelos, nombres, X_test, y_test)

print("\n" + "="*50)
print("COMPARACIÓN FINAL DE MODELOS")
print("="*50)
print(resultados_df.to_string(index=False))

# ============================================================
# 🔹 SECCIÓN 7: VISUALIZACIÓN DE RESULTADOS
# ============================================================

def visualizar_resultados(resultados_df):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    axes[0, 0].bar(resultados_df['Modelo'], resultados_df['Accuracy'])
    axes[0, 0].set_title('Comparación de Accuracy')
    axes[0, 0].set_ylabel('Accuracy')

    axes[0, 1].bar(resultados_df['Modelo'], resultados_df['CV Mean'],
                   yerr=resultados_df['CV Std'], capsize=5)
    axes[0, 1].set_title('Validación Cruzada (5-fold)')
    axes[0, 1].set_ylabel('CV Score')

    # ✅ Importancia de características (XGBoost)
    importancias = model_xgb_opt.best_estimator_.feature_importances_
    indices = np.argsort(importancias)[::-1][:10]
    features = X_train.columns
    axes[1, 0].bar(range(10), importancias[indices])
    axes[1, 0].set_title('Top 10 Características (XGBoost)')
    axes[1, 0].set_xticks(range(10))
    axes[1, 0].set_xticklabels(features[indices], rotation=45)

    # Matriz de confusión del mejor modelo
    mejor_modelo_idx = resultados_df['Accuracy'].idxmax()
    mejor_modelo = modelos[mejor_modelo_idx].best_estimator_
    mejor_nombre = resultados_df.loc[mejor_modelo_idx, 'Modelo']
    y_pred_best = mejor_modelo.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_best)
    sns.heatmap(cm, annot=True, fmt='d', ax=axes[1, 1])
    axes[1, 1].set_title(f'Matriz de Confusión - {mejor_nombre}')
    axes[1, 1].set_xlabel('Predicho')
    axes[1, 1].set_ylabel('Real')

    plt.tight_layout()
    plt.show()

# Ejecutar visualización
visualizar_resultados(resultados_df)
