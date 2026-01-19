# %% [markdown]
# # Sesión 1: Introducción a las Redes Neuronales
# ## Ejercicios Prácticos Guiados
# 
# ### Contenido:
# 1. **Experimentación con Funciones de Activación**
# 2. **Construcción de Neurona desde Cero**
# 3. **Análisis del Teorema de Aproximación Universal**
# 4. **Clasificación Financiera: Predicción de Tendencias**
# 5. **Impacto de Hiperparámetros**

# %% [markdown]
# ---
# ## Setup Inicial

# %%
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import make_classification, make_moons, make_circles
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc

# Configuración
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
np.random.seed(42)

print("✅ Librerías importadas correctamente")

# %% [markdown]
# ---
# ## 🎯 EJERCICIO 1: Análisis Profundo de Funciones de Activación

# %% [markdown]
# ### 1.1 Implementación de todas las funciones

# %%
class ActivationFunctions:
    """Colección completa de funciones de activación"""
    
    @staticmethod
    def sigmoid(x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    @staticmethod
    def tanh(x):
        return np.tanh(x)
    
    @staticmethod
    def relu(x):
        return np.maximum(0, x)
    
    @staticmethod
    def leaky_relu(x, alpha=0.01):
        return np.where(x > 0, x, alpha * x)
    
    @staticmethod
    def elu(x, alpha=1.0):
        return np.where(x > 0, x, alpha * (np.exp(x) - 1))
    
    @staticmethod
    def swish(x):
        return x * ActivationFunctions.sigmoid(x)
    
    @staticmethod
    def softplus(x):
        return np.log(1 + np.exp(np.clip(x, -500, 500)))

# Test
x_test = np.array([-2, -1, 0, 1, 2])
print(f"Sigmoid({x_test}) = {ActivationFunctions.sigmoid(x_test)}")
print(f"ReLU({x_test}) = {ActivationFunctions.relu(x_test)}")

# %% [markdown]
# ### 1.2 Visualización Comparativa

# %%
def comparar_activaciones():
    """Compara todas las funciones de activación visualmente"""
    x = np.linspace(-5, 5, 1000)
    
    funciones = {
        'Sigmoid': ActivationFunctions.sigmoid,
        'Tanh': ActivationFunctions.tanh,
        'ReLU': ActivationFunctions.relu,
        'Leaky ReLU': ActivationFunctions.leaky_relu,
        'ELU': ActivationFunctions.elu,
        'Swish': ActivationFunctions.swish,
        'Softplus': ActivationFunctions.softplus
    }
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    
    for idx, (nombre, func) in enumerate(funciones.items()):
        axes[idx].plot(x, func(x), linewidth=2.5)
        axes[idx].set_title(nombre, fontsize=12, fontweight='bold')
        axes[idx].grid(True, alpha=0.3)
        axes[idx].axhline(y=0, color='k', linestyle='--', alpha=0.3)
        axes[idx].axvline(x=0, color='k', linestyle='--', alpha=0.3)
        axes[idx].set_xlabel('x')
        axes[idx].set_ylabel('σ(x)')
    
    # Última subplot: comparación superpuesta
    axes[-1].set_title('Comparación Global', fontweight='bold')
    for nombre, func in funciones.items():
        axes[-1].plot(x, func(x), label=nombre, linewidth=1.5, alpha=0.7)
    axes[-1].legend(fontsize=8)
    axes[-1].grid(True, alpha=0.3)
    axes[-1].axhline(y=0, color='k', linestyle='--', alpha=0.3)
    axes[-1].axvline(x=0, color='k', linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    plt.show()

comparar_activaciones()

# %% [markdown]
# **📝 PREGUNTA PARA REFLEXIONAR:**
# - ¿Qué función es mejor para valores muy negativos?
# - ¿Cuál evita el problema del "dying ReLU"?
# - ¿Por qué Swish está ganando popularidad en arquitecturas modernas?

# %% [markdown]
# ---
# ## 🧠 EJERCICIO 2: Neurona Artificial Interactiva

# %% [markdown]
# ### 2.1 Implementación completa de una neurona

# %%
class Neurona:
    """Neurona artificial con visualización"""
    
    def __init__(self, n_inputs, activation='sigmoid'):
        self.weights = np.random.randn(n_inputs) * 0.5
        self.bias = np.random.randn() * 0.5
        self.activation_name = activation
        
        # Mapeo de activaciones
        self.activations = {
            'sigmoid': ActivationFunctions.sigmoid,
            'tanh': ActivationFunctions.tanh,
            'relu': ActivationFunctions.relu,
            'leaky_relu': ActivationFunctions.leaky_relu
        }
    
    def forward(self, x):
        """Propagación hacia adelante"""
        self.input = x
        self.z = np.dot(x, self.weights) + self.bias
        self.output = self.activations[self.activation_name](self.z)
        return self.output
    
    def visualizar_decision(self, X_range=(-3, 3), num_points=100):
        """Visualiza la función de decisión de la neurona"""
        if len(self.weights) != 2:
            print("⚠️ Visualización solo disponible para 2 inputs")
            return
        
        x1 = np.linspace(X_range[0], X_range[1], num_points)
        x2 = np.linspace(X_range[0], X_range[1], num_points)
        X1, X2 = np.meshgrid(x1, x2)
        
        Z = np.zeros_like(X1)
        for i in range(num_points):
            for j in range(num_points):
                Z[i, j] = self.forward(np.array([X1[i, j], X2[i, j]]))
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Contour plot
        contour = ax1.contourf(X1, X2, Z, levels=20, cmap='RdYlBu_r', alpha=0.8)
        ax1.contour(X1, X2, Z, levels=[0.5], colors='black', linewidths=2)
        plt.colorbar(contour, ax=ax1, label='Output')
        ax1.set_xlabel('Input x₁', fontsize=12)
        ax1.set_ylabel('Input x₂', fontsize=12)
        ax1.set_title(f'Función de Decisión ({self.activation_name})', fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Vector de pesos
        ax2.quiver(0, 0, self.weights[0], self.weights[1], 
                  angles='xy', scale_units='xy', scale=1, color='red', width=0.01)
        ax2.set_xlim(-2, 2)
        ax2.set_ylim(-2, 2)
        ax2.set_xlabel('w₁', fontsize=12)
        ax2.set_ylabel('w₂', fontsize=12)
        ax2.set_title('Vector de Pesos', fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.axhline(y=0, color='k', linestyle='--', alpha=0.3)
        ax2.axvline(x=0, color='k', linestyle='--', alpha=0.3)
        ax2.text(self.weights[0]/2, self.weights[1]/2, 
                f'  w=[{self.weights[0]:.2f}, {self.weights[1]:.2f}]\n  b={self.bias:.2f}',
                fontsize=10)
        
        plt.tight_layout()
        plt.show()

# Crear y visualizar neurona
neurona = Neurona(n_inputs=2, activation='sigmoid')
print(f"Pesos: {neurona.weights}")
print(f"Bias: {neurona.bias}")

# Prueba
x_test = np.array([1.0, 0.5])
output = neurona.forward(x_test)
print(f"\nInput: {x_test}")
print(f"Output: {output:.4f}")

# Visualizar
neurona.visualizar_decision()

# %% [markdown]
# **🔧 TAREA:**
# - Modifica los pesos manualmente y observa cómo cambia la frontera de decisión
# - Prueba con diferentes funciones de activación

# %%
# TU CÓDIGO AQUÍ: Experimenta modificando la neurona
# neurona.weights = np.array([...])
# neurona.bias = ...
# neurona.visualizar_decision()

# %% [markdown]
# ---
# ## 📊 EJERCICIO 3: Teorema de Aproximación Universal

# %% [markdown]
# ### 3.1 Aproximando funciones complejas

# %%
def teorema_aproximacion_universal():
    """
    Demuestra cómo una red neuronal puede aproximar funciones arbitrarias
    """
    from sklearn.neural_network import MLPRegressor
    
    # Función objetivo compleja
    def funcion_objetivo(x):
        return np.sin(2 * np.pi * x) + 0.5 * np.sin(4 * np.pi * x)
    
    # Generar datos
    X_train = np.linspace(0, 1, 100).reshape(-1, 1)
    y_train = funcion_objetivo(X_train.ravel())
    
    X_test = np.linspace(0, 1, 200).reshape(-1, 1)
    y_test = funcion_objetivo(X_test.ravel())
    
    # Probar diferentes arquitecturas
    arquitecturas = [
        (5,),
        (10,),
        (20,),
        (50,),
        (10, 10),
        (20, 20)
    ]
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for idx, hidden_layers in enumerate(arquitecturas):
        mlp = MLPRegressor(
            hidden_layer_sizes=hidden_layers,
            activation='relu',
            max_iter=2000,
            random_state=42
        )
        mlp.fit(X_train, y_train)
        y_pred = mlp.predict(X_test)
        
        mse = np.mean((y_test - y_pred)**2)
        
        axes[idx].plot(X_test, y_test, 'b-', linewidth=2, label='Real', alpha=0.7)
        axes[idx].plot(X_test, y_pred, 'r--', linewidth=2, label='Predicción')
        axes[idx].set_title(f'Capas: {hidden_layers}\nMSE: {mse:.4f}', fontweight='bold')
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)
    
    plt.suptitle('Teorema de Aproximación Universal', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.show()

teorema_aproximacion_universal()

# %% [markdown]
# **💡 OBSERVACIONES:**
# - Redes más profundas/anchas aproximan mejor funciones complejas
# - Existe un trade-off entre complejidad y overfitting
# - El teorema garantiza la existencia, pero no la eficiencia del entrenamiento

# %% [markdown]
# ---
# ## 💰 EJERCICIO 4: Aplicación Financiera Real

# %% [markdown]
# ### 4.1 Predicción de Dirección del Mercado

# %%
def clasificacion_mercado_financiero():
    """
    Simula predicción de tendencia del mercado usando indicadores técnicos
    """
    from sklearn.neural_network import MLPClassifier
    from sklearn.metrics import classification_report, roc_auc_score
    
    # Simular datos de mercado
    np.random.seed(42)
    n_samples = 1000
    
    # Features: RSI, MACD, ATR, Volumen, MA_ratio, etc.
    feature_names = ['RSI', 'MACD', 'Signal', 'ATR', 'Volume_ratio', 
                    'MA_20_50_ratio', 'BB_width', 'Momentum', 'ROC', 'OBV']
    
    X, y = make_classification(
        n_samples=n_samples,
        n_features=len(feature_names),
        n_informative=8,
        n_redundant=2,
        n_classes=2,
        class_sep=0.8,
        random_state=42
    )
    
    # Normalizar
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    
    # Split temporal (simula datos secuenciales)
    train_size = int(0.8 * len(X))
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    print("📈 DATOS DEL MERCADO")
    print(f"Train: {X_train.shape[0]} días | Test: {X_test.shape[0]} días")
    print(f"Features: {', '.join(feature_names)}")
    print(f"Clases: 0=Bajada, 1=Subida")
    print(f"\nDistribución train: {np.bincount(y_train)}")
    print(f"Distribución test: {np.bincount(y_test)}\n")
    
    # Entrenar red neuronal
    mlp = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation='relu',
        solver='adam',
        max_iter=500,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.2
    )
    
    print("🚀 Entrenando modelo...")
    mlp.fit(X_train, y_train)
    
    # Predicciones
    y_pred_train = mlp.predict(X_train)
    y_pred_test = mlp.predict(X_test)
    y_proba_test = mlp.predict_proba(X_test)[:, 1]
    
    # Métricas
    acc_train = accuracy_score(y_train, y_pred_train)
    acc_test = accuracy_score(y_test, y_pred_test)
    auc_score = roc_auc_score(y_test, y_proba_test)
    
    print(f"\n{'='*60}")
    print("📊 RESULTADOS")
    print(f"{'='*60}")
    print(f"Accuracy Train: {acc_train:.4f} ({acc_train*100:.2f}%)")
    print(f"Accuracy Test:  {acc_test:.4f} ({acc_test*100:.2f}%)")
    print(f"ROC-AUC:        {auc_score:.4f}")
    print(f"\nReporte Clasificación:")
    print(classification_report(y_test, y_pred_test, 
                               target_names=['Bajada', 'Subida']))
    
    # Visualizaciones
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    # 1. Curva de aprendizaje
    axes[0].plot(mlp.loss_curve_, linewidth=2)
    axes[0].set_xlabel('Iteración')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Curva de Aprendizaje', fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    # 2. Matriz de confusión
    cm = confusion_matrix(y_test, y_pred_test)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1],
               xticklabels=['Bajada', 'Subida'],
               yticklabels=['Bajada', 'Subida'])
    axes[1].set_title('Matriz de Confusión', fontweight='bold')
    axes[1].set_ylabel('Real')
    axes[1].set_xlabel('Predicción')
    
    # 3. Curva ROC
    fpr, tpr, _ = roc_curve(y_test, y_proba_test)
    axes[2].plot(fpr, tpr, linewidth=2, label=f'AUC = {auc_score:.3f}')
    axes[2].plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    axes[2].set_xlabel('False Positive Rate')
    axes[2].set_ylabel('True Positive Rate')
    axes[2].set_title('Curva ROC', fontweight='bold')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return mlp, X_test, y_test

modelo, X_test, y_test = clasificacion_mercado_financiero()

# %% [markdown]
# **💼 APLICACIÓN PRÁCTICA:**
# - Este modelo podría usarse como señal de trading
# - Combinar con análisis fundamental y gestión de riesgo
# - Backtesting es crucial antes de deployment

# %% [markdown]
# ---
# ## ⚙️ EJERCICIO 5: Análisis de Hiperparámetros

# %% [markdown]
# ### 5.1 Impacto del Learning Rate

# %%
def impacto_learning_rate():
    """Analiza cómo diferentes learning rates afectan el entrenamiento"""
    from sklearn.neural_network import MLPClassifier
    
    # Datos
    X, y = make_classification(n_samples=500, n_features=10, random_state=42)
    X = StandardScaler().fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    learning_rates = [0.0001, 0.001, 0.01, 0.1, 1.0]
    
    fig, axes = plt.subplots(1, len(learning_rates), figsize=(18, 4))
    
    for idx, lr in enumerate(learning_rates):
        mlp = MLPClassifier(
            hidden_layer_sizes=(16, 8),
            activation='relu',
            solver='sgd',
            learning_rate_init=lr,
            max_iter=200,
            random_state=42
        )
        
        mlp.fit(X_train, y_train)
        acc_test = mlp.score(X_test, y_test)
        
        axes[idx].plot(mlp.loss_curve_, linewidth=2)
        axes[idx].set_title(f'LR={lr}\nAcc={acc_test:.3f}', fontweight='bold')
        axes[idx].set_xlabel('Epoch')
        axes[idx].set_ylabel('Loss')
        axes[idx].grid(True, alpha=0.3)
        axes[idx].set_ylim(0, max(mlp.loss_curve_) * 1.1)
    
    plt.suptitle('Impacto del Learning Rate', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

impacto_learning_rate()

# %% [markdown]
# ### 5.2 Profundidad vs Anchura

# %%
def profundidad_vs_anchura():
    """Compara redes profundas vs anchas"""
    from sklearn.neural_network import MLPClassifier
    
    X, y = make_moons(n_samples=500, noise=0.2, random_state=42)
    X = StandardScaler().fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    
    arquitecturas = {
        'Shallow Wide': (128,),
        'Medium': (32, 32),
        'Deep Narrow': (16, 16, 16, 16),
        'Deep Wide': (64, 64, 64),
        'Very Deep': (32, 32, 32, 32, 32)
    }
    
    resultados = []
    
    for nombre, capas in arquitecturas.items():
        mlp = MLPClassifier(
            hidden_layer_sizes=capas,
            max_iter=1000,
            random_state=42
        )
        mlp.fit(X_train, y_train)
        
        acc_train = mlp.score(X_train, y_train)
        acc_test = mlp.score(X_test, y_test)
        n_params = sum(w.size for w in mlp.coefs_) + sum(b.size for b in mlp.intercepts_)
        
        resultados.append({
            'Arquitectura': nombre,
            'Capas': str(capas),
            'Parámetros': n_params,
            'Acc Train': acc_train,
            'Acc Test': acc_test,
            'Overfitting': acc_train - acc_test
        })
    
    df = pd.DataFrame(resultados)
    print("\n📊 COMPARACIÓN DE ARQUITECTURAS")
    print("="*80)
    print(df.to_string(index=False))
    
    # Visualización
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    x_pos = np.arange(len(df))
    axes[0].bar(x_pos - 0.2, df['Acc Train'], 0.4, label='Train', alpha=0.8)
    axes[0].bar(x_pos + 0.2, df['Acc Test'], 0.4, label='Test', alpha=0.8)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(df['Arquitectura'], rotation=45, ha='right')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('Rendimiento por Arquitectura', fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')
    
    axes[1].scatter(df['Parámetros'], df['Acc Test'], s=200, alpha=0.6)
    for idx, row in df.iterrows():
        axes[1].annotate(row['Arquitectura'], 
                        (row['Parámetros'], row['Acc Test']),
                        fontsize=8, ha='center')
    axes[1].set_xlabel('Número de Parámetros')
    axes[1].set_ylabel('Accuracy Test')
    axes[1].set_title('Complejidad vs Rendimiento', fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

profundidad_vs_anchura()

# %% [markdown]
# **🎓 CONCLUSIONES:**
# - Más parámetros ≠ mejor rendimiento
# - El overfitting aumenta con la complejidad
# - La arquitectura óptima depende del problema

# %% [markdown]
# ---
# ## 📚 EJERCICIOS ADICIONALES PROPUESTOS

# %% [markdown]
# ### 💪 Desafíos para practicar:
# 
# 1. **Implementa Batch Normalization:**
#    - Añade normalización por lotes a tu red neuronal
#    - Compara la convergencia con y sin Batch Norm
# 
# 2. **Early Stopping Manual:**
#    - Implementa tu propia lógica de early stopping
#    - Monitorea validation loss y detén cuando no mejore
# 
# 3. **Regularización L1/L2:**
#    - Añade penalización L2 a los pesos
#    - Compara el efecto en overfitting
# 
# 4. **Datos Financieros Reales:**
#    - Descarga datos de Yahoo Finance (yfinance)
#    - Calcula indicadores técnicos reales
#    - Entrena un modelo para predicción de precios
# 
# 5. **Visualización de Embeddings:**
#    - Extrae la última capa oculta como embedding
#    - Visualiza con t-SNE o PCA en 2D
#    - ¿Las clases están bien separadas?

# %%
# 🚀 ESPACIO PARA TUS EXPERIMENTOS

# Tu código aquí...

# %% [markdown]
# ---
# ## ✅ Checklist de Conceptos Clave
# 
# Al finalizar esta sesión deberías entender:
# 
# - ✅ La diferencia entre Econometría y Deep Learning
# - ✅ Cómo funciona una neurona artificial matemáticamente
# - ✅ El rol de las funciones de activación (no-linealidad)
# - ✅ Por qué ReLU es el estándar de la industria
# - ✅ Qué es el Teorema de Aproximación Universal
# - ✅ Cómo se estructura una red neuronal (capas)
# - ✅ El impacto de hiperparámetros (learning rate, arquitectura)
# - ✅ El trade-off entre complejidad y overfitting
# 
# **📖 Lecturas Recomendadas:**
# - Nielsen, M. "Neural Networks and Deep Learning" (Capítulo 1)
# - Goodfellow et al. "Deep Learning" (Capítulo 6)
# - "Universal Approximation Theorem" - Wikipedia

# %% [markdown]
# ---
# **Fin del Notebook - Sesión 1**
# 
# 🎓 **Universidad:** [Tu Universidad]  
# 📚 **Asignatura:** Redes Neuronales y Aplicaciones Financieras  
# 👨‍🏫 **Profesor:** [Tu Nombre]