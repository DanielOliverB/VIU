"""
SESIÓN 1: INTRODUCCIÓN A LAS REDES NEURONALES
Material Didáctico - Código Python
Redes Neuronales y Aplicaciones Financieras
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Configuración para gráficos
plt.style.use('seaborn-v0_8-darkgrid')
np.random.seed(42)

# ==============================================================================
# PARTE 1: FUNCIONES DE ACTIVACIÓN
# ==============================================================================

class ActivationFunctions:
    """Implementación de funciones de activación comunes"""
    
    @staticmethod
    def sigmoid(x):
        """Sigmoid: σ(x) = 1 / (1 + e^-x)"""
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))  # clip para evitar overflow
    
    @staticmethod
    def sigmoid_derivative(x):
        """Derivada de sigmoid: σ'(x) = σ(x) * (1 - σ(x))"""
        s = ActivationFunctions.sigmoid(x)
        return s * (1 - s)
    
    @staticmethod
    def tanh(x):
        """Tanh: σ(x) = (e^x - e^-x) / (e^x + e^-x)"""
        return np.tanh(x)
    
    @staticmethod
    def tanh_derivative(x):
        """Derivada de tanh: σ'(x) = 1 - tanh²(x)"""
        return 1 - np.tanh(x)**2
    
    @staticmethod
    def relu(x):
        """ReLU: σ(x) = max(0, x)"""
        return np.maximum(0, x)
    
    @staticmethod
    def relu_derivative(x):
        """Derivada de ReLU: σ'(x) = 1 si x > 0, sino 0"""
        return (x > 0).astype(float)
    
    @staticmethod
    def leaky_relu(x, alpha=0.01):
        """Leaky ReLU: σ(x) = max(αx, x)"""
        return np.where(x > 0, x, alpha * x)
    
    @staticmethod
    def softmax(x):
        """Softmax para clasificación multiclase"""
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def visualizar_activaciones():
    """Visualiza todas las funciones de activación"""
    x = np.linspace(-5, 5, 100)
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Funciones de Activación y sus Derivadas', fontsize=16, fontweight='bold')
    
    funciones = [
        ('Sigmoid', ActivationFunctions.sigmoid, ActivationFunctions.sigmoid_derivative),
        ('Tanh', ActivationFunctions.tanh, ActivationFunctions.tanh_derivative),
        ('ReLU', ActivationFunctions.relu, ActivationFunctions.relu_derivative),
    ]
    
    for idx, (nombre, func, deriv) in enumerate(funciones):
        # Función
        axes[0, idx].plot(x, func(x), 'b-', linewidth=2, label=nombre)
        axes[0, idx].grid(True, alpha=0.3)
        axes[0, idx].set_title(f'{nombre}', fontweight='bold')
        axes[0, idx].set_xlabel('x')
        axes[0, idx].set_ylabel('σ(x)')
        axes[0, idx].legend()
        axes[0, idx].axhline(y=0, color='k', linestyle='--', alpha=0.3)
        axes[0, idx].axvline(x=0, color='k', linestyle='--', alpha=0.3)
        
        # Derivada
        axes[1, idx].plot(x, deriv(x), 'r-', linewidth=2, label=f"σ'(x)")
        axes[1, idx].grid(True, alpha=0.3)
        axes[1, idx].set_title(f'Derivada de {nombre}', fontweight='bold')
        axes[1, idx].set_xlabel('x')
        axes[1, idx].set_ylabel("σ'(x)")
        axes[1, idx].legend()
        axes[1, idx].axhline(y=0, color='k', linestyle='--', alpha=0.3)
        axes[1, idx].axvline(x=0, color='k', linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    plt.show()


# ==============================================================================
# PARTE 2: NEURONA ARTIFICIAL
# ==============================================================================

class Neurona:
    """Implementación de una neurona artificial individual"""
    
    def __init__(self, n_inputs, activation='sigmoid'):
        """
        Inicializa la neurona
        
        Args:
            n_inputs: Número de inputs
            activation: Función de activación ('sigmoid', 'tanh', 'relu')
        """
        # Inicialización de pesos (Xavier/Glorot)
        self.weights = np.random.randn(n_inputs) * np.sqrt(2.0 / n_inputs)
        self.bias = 0.0
        self.activation = activation
        
        # Funciones de activación
        self.activation_functions = {
            'sigmoid': (ActivationFunctions.sigmoid, ActivationFunctions.sigmoid_derivative),
            'tanh': (ActivationFunctions.tanh, ActivationFunctions.tanh_derivative),
            'relu': (ActivationFunctions.relu, ActivationFunctions.relu_derivative)
        }
    
    def forward(self, x):
        """
        Propagación hacia adelante
        
        Args:
            x: Array de inputs
            
        Returns:
            output: Salida de la neurona
        """
        # Suma ponderada
        self.z = np.dot(x, self.weights) + self.bias
        
        # Aplicar activación
        activation_func, _ = self.activation_functions[self.activation]
        self.output = activation_func(self.z)
        
        return self.output
    
    def __repr__(self):
        return f"Neurona(inputs={len(self.weights)}, activation={self.activation})"


def ejemplo_neurona():
    """Ejemplo práctico de una neurona"""
    print("="*70)
    print("EJEMPLO: NEURONA ARTIFICIAL")
    print("="*70)
    
    # Crear neurona con 3 inputs
    neurona = Neurona(n_inputs=3, activation='sigmoid')
    
    print(f"\n{neurona}")
    print(f"Pesos iniciales: {neurona.weights}")
    print(f"Bias inicial: {neurona.bias}")
    
    # Input de ejemplo (por ejemplo, 3 ratios financieros)
    x = np.array([0.5, -0.3, 0.8])
    print(f"\nInput: {x}")
    
    # Forward pass
    output = neurona.forward(x)
    
    print(f"\nCálculo paso a paso:")
    print(f"z = w·x + b = {neurona.weights} · {x} + {neurona.bias}")
    print(f"z = {neurona.z:.4f}")
    print(f"σ(z) = sigmoid({neurona.z:.4f}) = {output:.4f}")
    
    return neurona


# ==============================================================================
# PARTE 3: RED NEURONAL SIMPLE (DESDE CERO)
# ==============================================================================

class RedNeuronalSimple:
    """Red neuronal feedforward simple implementada desde cero"""
    
    def __init__(self, architecture, activation='relu', output_activation='sigmoid'):
        """
        Inicializa la red neuronal
        
        Args:
            architecture: Lista con número de neuronas por capa [input, hidden1, ..., output]
            activation: Función de activación para capas ocultas
            output_activation: Función de activación para capa de salida
        """
        self.architecture = architecture
        self.n_layers = len(architecture) - 1
        self.activation = activation
        self.output_activation = output_activation
        
        # Inicializar pesos y biases
        self.weights = []
        self.biases = []
        
        for i in range(self.n_layers):
            # Xavier/He initialization
            if activation == 'relu':
                w = np.random.randn(architecture[i], architecture[i+1]) * np.sqrt(2.0 / architecture[i])
            else:
                w = np.random.randn(architecture[i], architecture[i+1]) * np.sqrt(1.0 / architecture[i])
            
            b = np.zeros((1, architecture[i+1]))
            
            self.weights.append(w)
            self.biases.append(b)
        
        # Para almacenar activaciones durante forward pass
        self.activations = []
        self.z_values = []
    
    def forward(self, X):
        """Propagación hacia adelante"""
        self.activations = [X]
        self.z_values = []
        
        for i in range(self.n_layers):
            # Suma ponderada
            z = np.dot(self.activations[-1], self.weights[i]) + self.biases[i]
            self.z_values.append(z)
            
            # Activación
            if i == self.n_layers - 1:  # Última capa
                if self.output_activation == 'sigmoid':
                    a = ActivationFunctions.sigmoid(z)
                elif self.output_activation == 'softmax':
                    a = ActivationFunctions.softmax(z)
                else:
                    a = z  # Linear
            else:  # Capas ocultas
                if self.activation == 'relu':
                    a = ActivationFunctions.relu(z)
                elif self.activation == 'tanh':
                    a = ActivationFunctions.tanh(z)
                else:
                    a = ActivationFunctions.sigmoid(z)
            
            self.activations.append(a)
        
        return self.activations[-1]
    
    def backward(self, X, y, learning_rate=0.01):
        """Propagación hacia atrás (backpropagation)"""
        m = X.shape[0]
        
        # Calcular gradientes
        deltas = [None] * self.n_layers
        
        # Delta de la última capa
        if self.output_activation == 'sigmoid':
            deltas[-1] = self.activations[-1] - y
        
        # Backpropagation
        for i in range(self.n_layers - 2, -1, -1):
            if self.activation == 'relu':
                derivative = ActivationFunctions.relu_derivative(self.z_values[i])
            elif self.activation == 'tanh':
                derivative = ActivationFunctions.tanh_derivative(self.z_values[i])
            else:
                derivative = ActivationFunctions.sigmoid_derivative(self.z_values[i])
            
            deltas[i] = np.dot(deltas[i+1], self.weights[i+1].T) * derivative
        
        # Actualizar pesos y biases
        for i in range(self.n_layers):
            self.weights[i] -= learning_rate * np.dot(self.activations[i].T, deltas[i]) / m
            self.biases[i] -= learning_rate * np.sum(deltas[i], axis=0, keepdims=True) / m
    
    def train(self, X, y, epochs=1000, learning_rate=0.01, verbose=True):
        """Entrenar la red"""
        losses = []
        
        for epoch in range(epochs):
            # Forward pass
            y_pred = self.forward(X)
            
            # Calcular pérdida (binary cross-entropy)
            loss = -np.mean(y * np.log(y_pred + 1e-8) + (1 - y) * np.log(1 - y_pred + 1e-8))
            losses.append(loss)
            
            # Backward pass
            self.backward(X, y, learning_rate)
            
            if verbose and (epoch % 100 == 0 or epoch == epochs - 1):
                accuracy = np.mean((y_pred > 0.5) == y)
                print(f"Epoch {epoch:4d} | Loss: {loss:.4f} | Accuracy: {accuracy:.4f}")
        
        return losses
    
    def predict(self, X):
        """Hacer predicciones"""
        return self.forward(X)
    
    def __repr__(self):
        return f"RedNeuronal(architecture={self.architecture}, activation={self.activation})"


# ==============================================================================
# PARTE 4: EJEMPLO PRÁCTICO - CLASIFICACIÓN FINANCIERA
# ==============================================================================

def ejemplo_clasificacion_financiera():
    """
    Ejemplo: Predicción de movimiento de acciones (Subida/Bajada)
    usando indicadores técnicos simulados
    """
    print("\n" + "="*70)
    print("EJEMPLO PRÁCTICO: CLASIFICACIÓN FINANCIERA")
    print("Predicción de Dirección del Mercado (Subida/Bajada)")
    print("="*70)
    
    # Generar datos sintéticos (simula indicadores técnicos)
    X, y = make_classification(
        n_samples=1000,
        n_features=10,  # 10 indicadores técnicos
        n_informative=8,
        n_redundant=2,
        n_classes=2,
        random_state=42
    )
    
    # Normalizar datos
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    
    # Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    y_train = y_train.reshape(-1, 1)
    y_test = y_test.reshape(-1, 1)
    
    print(f"\nDatos de entrenamiento: {X_train.shape}")
    print(f"Datos de prueba: {X_test.shape}")
    print(f"\nIndicadores (features): 10")
    print("Clases: 0 = Bajada, 1 = Subida")
    
    # Crear red neuronal
    # Arquitectura: 10 inputs -> 16 hidden -> 8 hidden -> 1 output
    red = RedNeuronalSimple(
        architecture=[10, 16, 8, 1],
        activation='relu',
        output_activation='sigmoid'
    )
    
    print(f"\n{red}")
    print(f"Total de parámetros: {sum(w.size for w in red.weights) + sum(b.size for b in red.biases)}")
    
    # Entrenar
    print("\nEntrenando la red...")
    losses = red.train(X_train, y_train, epochs=500, learning_rate=0.01, verbose=True)
    
    # Evaluar
    y_pred_train = red.predict(X_train)
    y_pred_test = red.predict(X_test)
    
    accuracy_train = np.mean((y_pred_train > 0.5) == y_train)
    accuracy_test = np.mean((y_pred_test > 0.5) == y_test)
    
    print(f"\n{'='*70}")
    print(f"RESULTADOS FINALES")
    print(f"{'='*70}")
    print(f"Accuracy Train: {accuracy_train:.4f} ({accuracy_train*100:.2f}%)")
    print(f"Accuracy Test:  {accuracy_test:.4f} ({accuracy_test*100:.2f}%)")
    
    # Visualizar curva de aprendizaje
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(losses, linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss (Binary Cross-Entropy)')
    plt.title('Curva de Aprendizaje', fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.scatter(range(len(y_test)), y_test, c='blue', alpha=0.5, label='Real', s=20)
    plt.scatter(range(len(y_pred_test)), y_pred_test, c='red', alpha=0.5, label='Predicción', s=20, marker='x')
    plt.xlabel('Muestra')
    plt.ylabel('Probabilidad de Subida')
    plt.title('Predicciones vs Real (Test Set)', fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return red, X_test, y_test


# ==============================================================================
# PARTE 5: COMPARACIÓN CON SKLEARN (Red Neuronal Moderna)
# ==============================================================================

def comparacion_sklearn():
    """Compara implementación propia con MLPClassifier de sklearn"""
    from sklearn.neural_network import MLPClassifier
    from sklearn.metrics import classification_report, confusion_matrix
    
    print("\n" + "="*70)
    print("COMPARACIÓN: Implementación Propia vs Sklearn")
    print("="*70)
    
    # Generar datos
    X, y = make_classification(n_samples=1000, n_features=10, n_informative=8,
                              n_redundant=2, random_state=42)
    X = StandardScaler().fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Sklearn MLPClassifier
    mlp = MLPClassifier(
        hidden_layer_sizes=(16, 8),
        activation='relu',
        solver='adam',
        max_iter=500,
        random_state=42
    )
    
    print("\nEntrenando MLPClassifier (sklearn)...")
    mlp.fit(X_train, y_train)
    
    y_pred_sklearn = mlp.predict(X_test)
    accuracy_sklearn = mlp.score(X_test, y_test)
    
    print(f"\nAccuracy Sklearn: {accuracy_sklearn:.4f} ({accuracy_sklearn*100:.2f}%)")
    print("\nReporte de Clasificación:")
    print(classification_report(y_test, y_pred_sklearn, target_names=['Bajada', 'Subida']))
    
    # Matriz de confusión
    cm = confusion_matrix(y_test, y_pred_sklearn)
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Matriz de Confusión', fontweight='bold')
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ['Bajada', 'Subida'])
    plt.yticks(tick_marks, ['Bajada', 'Subida'])
    
    # Añadir valores a la matriz
    thresh = cm.max() / 2.
    for i, j in np.ndindex(cm.shape):
        plt.text(j, i, format(cm[i, j], 'd'),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black")
    
    plt.ylabel('Etiqueta Real')
    plt.xlabel('Etiqueta Predicha')
    plt.tight_layout()
    plt.show()


# ==============================================================================
# EJERCICIOS PROPUESTOS
# ==============================================================================

def ejercicios():
    """Ejercicios para los estudiantes"""
    print("\n" + "="*70)
    print("EJERCICIOS PROPUESTOS")
    print("="*70)
    
    ejercicios_texto = """
    
    EJERCICIO 1: Funciones de Activación
    -------------------------------------
    a) Implementa la función Leaky ReLU y su derivada
    b) Compara visualmente ReLU vs Leaky ReLU
    c) ¿Cuándo es preferible Leaky ReLU sobre ReLU estándar?
    
    EJERCICIO 2: Neurona Individual
    --------------------------------
    a) Crea una neurona con 5 inputs y activación tanh
    b) Experimenta con diferentes valores de input
    c) Observa cómo cambia la salida al modificar los pesos
    
    EJERCICIO 3: Red Neuronal Personalizada
    ----------------------------------------
    a) Modifica la arquitectura de la red: prueba [10, 32, 16, 1]
    b) Cambia la función de activación a 'tanh'
    c) Experimenta con diferentes learning rates (0.001, 0.01, 0.1)
    d) ¿Cómo afecta cada cambio al rendimiento?
    
    EJERCICIO 4: Datos Financieros Reales
    --------------------------------------
    a) Descarga datos históricos de una acción (ej: usando yfinance)
    b) Calcula indicadores técnicos: RSI, MACD, Bandas de Bollinger
    c) Entrena una red para predecir la dirección del precio
    d) Evalúa el rendimiento con datos out-of-sample
    
    EJERCICIO 5: Análisis de Overfitting
    -------------------------------------
    a) Entrena una red muy profunda (ej: [10, 128, 64, 32, 16, 1])
    b) Compara accuracy en train vs test
    c) Implementa early stopping
    d) Añade regularización L2 a los pesos
    
    EJERCICIO 6: Comparación de Arquitecturas
    ------------------------------------------
    a) Compara redes: poco profunda vs muy profunda
    b) Compara: pocas neuronas vs muchas neuronas
    c) Documenta el trade-off entre complejidad y rendimiento
    
    """
    print(ejercicios_texto)


# ==============================================================================
# MAIN: EJECUTAR TODOS LOS EJEMPLOS
# ==============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("SESIÓN 1: INTRODUCCIÓN A LAS REDES NEURONALES")
    print("Material Didáctico Completo")
    print("="*70)
    
    # 1. Visualizar funciones de activación
    print("\n[1/5] Visualizando funciones de activación...")
    visualizar_activaciones()
    
    # 2. Ejemplo de neurona individual
    print("\n[2/5] Ejemplo de neurona artificial...")
    neurona = ejemplo_neurona()
    
    # 3. Red neuronal desde cero
    print("\n[3/5] Red neuronal desde cero...")
    red, X_test, y_test = ejemplo_clasificacion_financiera()
    
    # 4. Comparación con sklearn
    print("\n[4/5] Comparación con sklearn...")
    comparacion_sklearn()
    
    # 5. Ejercicios
    print("\n[5/5] Ejercicios propuestos...")
    ejercicios()
    
    print("\n" + "="*70)
    print("¡Material didáctico completado!")
    print("="*70)