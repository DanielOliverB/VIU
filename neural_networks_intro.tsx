import React, { useState } from 'react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, ScatterChart, Scatter } from 'recharts';
import { Brain, Cpu, Zap, TrendingUp, GitBranch } from 'lucide-react';

const NeuralNetworksIntro = () => {
  const [activeTab, setActiveTab] = useState('historia');
  const [activationFunction, setActivationFunction] = useState('relu');
  const [neuronInputs, setNeuronInputs] = useState({ x1: 0.5, x2: 0.3, w1: 0.8, w2: 0.6, b: 0.2 });

  // Datos históricos de la IA
  const historiaData = [
    { año: 1958, evento: 'Perceptrón', impacto: 30 },
    { año: 1974, evento: 'Primer Invierno IA', impacto: 10 },
    { año: 1986, evento: 'Backpropagation', impacto: 40 },
    { año: 1995, evento: 'Segundo Invierno', impacto: 20 },
    { año: 2012, evento: 'ImageNet (AlexNet)', impacto: 85 },
    { año: 2017, evento: 'Transformers', impacto: 95 },
    { año: 2022, evento: 'ChatGPT', impacto: 100 }
  ];

  // Funciones de activación
  const generateActivationData = (func) => {
    const data = [];
    for (let x = -5; x <= 5; x += 0.1) {
      let y;
      switch(func) {
        case 'sigmoid':
          y = 1 / (1 + Math.exp(-x));
          break;
        case 'tanh':
          y = Math.tanh(x);
          break;
        case 'relu':
          y = Math.max(0, x);
          break;
        case 'linear':
          y = x;
          break;
        default:
          y = x;
      }
      data.push({ x: x.toFixed(2), y: parseFloat(y.toFixed(3)) });
    }
    return data;
  };

  // Cálculo de la neurona
  const calculateNeuron = () => {
    const { x1, x2, w1, w2, b } = neuronInputs;
    const z = x1 * w1 + x2 * w2 + b;
    
    let activation;
    switch(activationFunction) {
      case 'sigmoid':
        activation = 1 / (1 + Math.exp(-z));
        break;
      case 'tanh':
        activation = Math.tanh(z);
        break;
      case 'relu':
        activation = Math.max(0, z);
        break;
      default:
        activation = z;
    }
    
    return { z: z.toFixed(3), activation: activation.toFixed(3) };
  };

  const result = calculateNeuron();

  const tabs = [
    { id: 'historia', label: 'Historia IA', icon: <Brain className="w-4 h-4" /> },
    { id: 'paradigma', label: 'Paradigma', icon: <GitBranch className="w-4 h-4" /> },
    { id: 'neurona', label: 'Neurona Artificial', icon: <Zap className="w-4 h-4" /> },
    { id: 'activacion', label: 'Activación', icon: <TrendingUp className="w-4 h-4" /> },
    { id: 'arquitectura', label: 'Arquitectura', icon: <Cpu className="w-4 h-4" /> }
  ];

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-50 to-indigo-100 p-6">
      <div className="max-w-6xl mx-auto">
        <header className="bg-white rounded-lg shadow-lg p-6 mb-6">
          <h1 className="text-3xl font-bold text-indigo-900 mb-2">
            Sesión 1: Introducción a las Redes Neuronales
          </h1>
          <p className="text-gray-600">Fundamentos Teóricos y Aplicaciones Financieras</p>
        </header>

        {/* Tabs */}
        <div className="bg-white rounded-lg shadow-lg mb-6">
          <div className="flex border-b overflow-x-auto">
            {tabs.map(tab => (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`flex items-center gap-2 px-6 py-4 font-medium transition-colors whitespace-nowrap ${
                  activeTab === tab.id
                    ? 'border-b-2 border-indigo-600 text-indigo-600'
                    : 'text-gray-500 hover:text-gray-700'
                }`}
              >
                {tab.icon}
                {tab.label}
              </button>
            ))}
          </div>

          <div className="p-6">
            {/* Historia de la IA */}
            {activeTab === 'historia' && (
              <div>
                <h2 className="text-2xl font-bold text-gray-800 mb-4">Evolución Histórica de la IA</h2>
                <div className="mb-6">
                  <ResponsiveContainer width="100%" height={300}>
                    <LineChart data={historiaData}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="año" />
                      <YAxis label={{ value: 'Impacto', angle: -90, position: 'insideLeft' }} />
                      <Tooltip />
                      <Legend />
                      <Line type="monotone" dataKey="impacto" stroke="#4f46e5" strokeWidth={3} name="Impacto Tecnológico" />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
                
                <div className="grid md:grid-cols-2 gap-4">
                  <div className="bg-indigo-50 p-4 rounded-lg">
                    <h3 className="font-bold text-indigo-900 mb-2">🚀 Hitos Clave</h3>
                    <ul className="space-y-2 text-sm">
                      <li><strong>1958:</strong> Perceptrón de Rosenblatt</li>
                      <li><strong>1974-1980:</strong> Primer invierno de la IA</li>
                      <li><strong>1986:</strong> Backpropagation popularizado</li>
                      <li><strong>2012:</strong> ImageNet - Deep Learning renace</li>
                      <li><strong>2017:</strong> Arquitectura Transformer</li>
                    </ul>
                  </div>
                  
                  <div className="bg-green-50 p-4 rounded-lg">
                    <h3 className="font-bold text-green-900 mb-2">💡 Tres Motores del Cambio</h3>
                    <ul className="space-y-2 text-sm">
                      <li><strong>Big Data:</strong> Datos estructurados y no estructurados</li>
                      <li><strong>Capacidad de Cómputo:</strong> GPUs y paralelización</li>
                      <li><strong>Madurez Algorítmica:</strong> Mejoras en optimización</li>
                    </ul>
                  </div>
                </div>
              </div>
            )}

            {/* Paradigma */}
            {activeTab === 'paradigma' && (
              <div>
                <h2 className="text-2xl font-bold text-gray-800 mb-4">La Gran Dicotomía: Econometría vs Deep Learning</h2>
                
                <div className="grid md:grid-cols-2 gap-6">
                  <div className="bg-blue-50 border-2 border-blue-300 p-6 rounded-lg">
                    <h3 className="text-xl font-bold text-blue-900 mb-4">📊 Econometría Clásica</h3>
                    <div className="space-y-3 text-sm">
                      <div>
                        <strong className="text-blue-800">Objetivo:</strong>
                        <p>Inferencia causal - entender el "por qué"</p>
                      </div>
                      <div>
                        <strong className="text-blue-800">Metodología:</strong>
                        <p>White Box - interpretabilidad completa</p>
                      </div>
                      <div>
                        <strong className="text-blue-800">Enfoque:</strong>
                        <p>Relaciones lineales, supuestos paramétricos</p>
                      </div>
                      <div>
                        <strong className="text-blue-800">Ejemplo:</strong>
                        <p>Y = β₀ + β₁X₁ + β₂X₂ + ε</p>
                      </div>
                      <div>
                        <strong className="text-blue-800">Ventaja:</strong>
                        <p>Interpretabilidad, intervalos de confianza</p>
                      </div>
                    </div>
                  </div>

                  <div className="bg-purple-50 border-2 border-purple-300 p-6 rounded-lg">
                    <h3 className="text-xl font-bold text-purple-900 mb-4">🤖 Deep Learning</h3>
                    <div className="space-y-3 text-sm">
                      <div>
                        <strong className="text-purple-800">Objetivo:</strong>
                        <p>Predicción pura - maximizar accuracy</p>
                      </div>
                      <div>
                        <strong className="text-purple-800">Metodología:</strong>
                        <p>Black Box - caja negra</p>
                      </div>
                      <div>
                        <strong className="text-purple-800">Enfoque:</strong>
                        <p>No-linealidades, Teorema Aproximación Universal</p>
                      </div>
                      <div>
                        <strong className="text-purple-800">Ejemplo:</strong>
                        <p>Ŷ = f(X; θ) con millones de parámetros</p>
                      </div>
                      <div>
                        <strong className="text-purple-800">Ventaja:</strong>
                        <p>Captura patrones complejos, alta precisión</p>
                      </div>
                    </div>
                  </div>
                </div>

                <div className="mt-6 bg-yellow-50 border-l-4 border-yellow-500 p-4">
                  <p className="text-sm">
                    <strong>💡 Teorema de Aproximación Universal:</strong> Una red neuronal con al menos una capa oculta 
                    y suficientes neuronas puede aproximar cualquier función continua con precisión arbitraria.
                  </p>
                </div>
              </div>
            )}

            {/* Neurona Artificial */}
            {activeTab === 'neurona' && (
              <div>
                <h2 className="text-2xl font-bold text-gray-800 mb-4">La Neurona Artificial</h2>
                
                <div className="grid md:grid-cols-2 gap-6 mb-6">
                  <div className="bg-gray-50 p-6 rounded-lg">
                    <h3 className="font-bold text-gray-800 mb-4">🧠 Analogía Biológica</h3>
                    <div className="space-y-2 text-sm">
                      <p><strong>Dendritas →</strong> Inputs (x₁, x₂, ..., xₙ)</p>
                      <p><strong>Sinapsis →</strong> Pesos (w₁, w₂, ..., wₙ)</p>
                      <p><strong>Soma →</strong> Suma ponderada (Σ)</p>
                      <p><strong>Axón →</strong> Función de activación</p>
                      <p><strong>Señal →</strong> Output (y)</p>
                    </div>
                  </div>

                  <div className="bg-indigo-50 p-6 rounded-lg">
                    <h3 className="font-bold text-indigo-800 mb-4">⚡ Fórmula Matemática</h3>
                    <div className="space-y-3 text-sm font-mono">
                      <p>z = Σ(wᵢ · xᵢ) + b</p>
                      <p>z = w₁x₁ + w₂x₂ + ... + wₙxₙ + b</p>
                      <p>y = σ(z)</p>
                      <p className="text-xs mt-2 font-sans">donde σ es la función de activación</p>
                    </div>
                  </div>
                </div>

                <div className="bg-white border-2 border-gray-200 p-6 rounded-lg">
                  <h3 className="font-bold text-gray-800 mb-4">🎮 Simulador de Neurona</h3>
                  
                  <div className="grid md:grid-cols-2 gap-4 mb-4">
                    <div>
                      <label className="block text-sm font-medium mb-1">Input x₁</label>
                      <input
                        type="range"
                        min="-2"
                        max="2"
                        step="0.1"
                        value={neuronInputs.x1}
                        onChange={(e) => setNeuronInputs({...neuronInputs, x1: parseFloat(e.target.value)})}
                        className="w-full"
                      />
                      <span className="text-sm">{neuronInputs.x1}</span>
                    </div>
                    
                    <div>
                      <label className="block text-sm font-medium mb-1">Peso w₁</label>
                      <input
                        type="range"
                        min="-2"
                        max="2"
                        step="0.1"
                        value={neuronInputs.w1}
                        onChange={(e) => setNeuronInputs({...neuronInputs, w1: parseFloat(e.target.value)})}
                        className="w-full"
                      />
                      <span className="text-sm">{neuronInputs.w1}</span>
                    </div>

                    <div>
                      <label className="block text-sm font-medium mb-1">Input x₂</label>
                      <input
                        type="range"
                        min="-2"
                        max="2"
                        step="0.1"
                        value={neuronInputs.x2}
                        onChange={(e) => setNeuronInputs({...neuronInputs, x2: parseFloat(e.target.value)})}
                        className="w-full"
                      />
                      <span className="text-sm">{neuronInputs.x2}</span>
                    </div>
                    
                    <div>
                      <label className="block text-sm font-medium mb-1">Peso w₂</label>
                      <input
                        type="range"
                        min="-2"
                        max="2"
                        step="0.1"
                        value={neuronInputs.w2}
                        onChange={(e) => setNeuronInputs({...neuronInputs, w2: parseFloat(e.target.value)})}
                        className="w-full"
                      />
                      <span className="text-sm">{neuronInputs.w2}</span>
                    </div>

                    <div>
                      <label className="block text-sm font-medium mb-1">Sesgo (bias) b</label>
                      <input
                        type="range"
                        min="-2"
                        max="2"
                        step="0.1"
                        value={neuronInputs.b}
                        onChange={(e) => setNeuronInputs({...neuronInputs, b: parseFloat(e.target.value)})}
                        className="w-full"
                      />
                      <span className="text-sm">{neuronInputs.b}</span>
                    </div>
                  </div>

                  <div className="bg-indigo-100 p-4 rounded-lg">
                    <p className="font-mono text-sm mb-2">
                      z = ({neuronInputs.x1} × {neuronInputs.w1}) + ({neuronInputs.x2} × {neuronInputs.w2}) + {neuronInputs.b} = <strong>{result.z}</strong>
                    </p>
                    <p className="font-mono text-sm">
                      y = {activationFunction}({result.z}) = <strong className="text-indigo-700 text-lg">{result.activation}</strong>
                    </p>
                  </div>
                </div>
              </div>
            )}

            {/* Funciones de Activación */}
            {activeTab === 'activacion' && (
              <div>
                <h2 className="text-2xl font-bold text-gray-800 mb-4">Funciones de Activación</h2>
                
                <div className="mb-6">
                  <div className="flex gap-2 mb-4 flex-wrap">
                    {['sigmoid', 'tanh', 'relu', 'linear'].map(func => (
                      <button
                        key={func}
                        onClick={() => setActivationFunction(func)}
                        className={`px-4 py-2 rounded-lg font-medium transition-colors ${
                          activationFunction === func
                            ? 'bg-indigo-600 text-white'
                            : 'bg-gray-200 text-gray-700 hover:bg-gray-300'
                        }`}
                      >
                        {func.toUpperCase()}
                      </button>
                    ))}
                  </div>

                  <ResponsiveContainer width="100%" height={300}>
                    <LineChart data={generateActivationData(activationFunction)}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="x" label={{ value: 'x', position: 'insideBottomRight', offset: -5 }} />
                      <YAxis label={{ value: 'σ(x)', angle: -90, position: 'insideLeft' }} />
                      <Tooltip />
                      <Line type="monotone" dataKey="y" stroke="#8b5cf6" strokeWidth={2} dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>

                <div className="grid md:grid-cols-2 gap-4">
                  {activationFunction === 'sigmoid' && (
                    <div className="bg-purple-50 p-4 rounded-lg col-span-2">
                      <h3 className="font-bold text-purple-900 mb-2">Sigmoid: σ(x) = 1 / (1 + e⁻ˣ)</h3>
                      <ul className="space-y-1 text-sm">
                        <li>✅ Rango: (0, 1) - ideal para probabilidades</li>
                        <li>✅ Diferenciable y suave</li>
                        <li>❌ Vanishing gradient en extremos</li>
                        <li>❌ No centrada en cero</li>
                        <li>📊 Uso: Capa de salida en clasificación binaria</li>
                      </ul>
                    </div>
                  )}

                  {activationFunction === 'tanh' && (
                    <div className="bg-blue-50 p-4 rounded-lg col-span-2">
                      <h3 className="font-bold text-blue-900 mb-2">Tanh: σ(x) = (eˣ - e⁻ˣ) / (eˣ + e⁻ˣ)</h3>
                      <ul className="space-y-1 text-sm">
                        <li>✅ Rango: (-1, 1) - centrada en cero</li>
                        <li>✅ Mejor que sigmoid para capas ocultas</li>
                        <li>❌ También sufre vanishing gradient</li>
                        <li>📊 Uso: Capas ocultas en redes recurrentes (LSTM)</li>
                      </ul>
                    </div>
                  )}

                  {activationFunction === 'relu' && (
                    <div className="bg-green-50 p-4 rounded-lg col-span-2">
                      <h3 className="font-bold text-green-900 mb-2">ReLU: σ(x) = max(0, x)</h3>
                      <ul className="space-y-1 text-sm">
                        <li>✅ Computacionalmente eficiente</li>
                        <li>✅ No sufre vanishing gradient (para x {'>'} 0)</li>
                        <li>✅ Estándar de la industria</li>
                        <li>❌ "Dying ReLU" problem (neuronas muertas)</li>
                        <li>📊 Uso: Capas ocultas en CNN y redes profundas</li>
                      </ul>
                    </div>
                  )}

                  {activationFunction === 'linear' && (
                    <div className="bg-gray-50 p-4 rounded-lg col-span-2">
                      <h3 className="font-bold text-gray-900 mb-2">Linear: σ(x) = x</h3>
                      <ul className="space-y-1 text-sm">
                        <li>✅ Simple y rápida</li>
                        <li>❌ Sin no-linealidad: red profunda = regresión lineal</li>
                        <li>❌ No puede modelar relaciones complejas</li>
                        <li>📊 Uso: Capa de salida en regresión</li>
                      </ul>
                    </div>
                  )}
                </div>

                <div className="mt-4 bg-red-50 border-l-4 border-red-500 p-4">
                  <p className="text-sm">
                    <strong>⚠️ Importancia de la No-linealidad:</strong> Sin funciones de activación no lineales, 
                    una red neuronal profunda de N capas sería matemáticamente equivalente a una sola capa lineal. 
                    Las activaciones permiten aproximar funciones complejas.
                  </p>
                </div>
              </div>
            )}

            {/* Arquitectura */}
            {activeTab === 'arquitectura' && (
              <div>
                <h2 className="text-2xl font-bold text-gray-800 mb-4">Arquitectura de Redes Neuronales</h2>
                
                <div className="bg-gradient-to-r from-blue-100 to-purple-100 p-8 rounded-lg mb-6">
                  <div className="flex justify-between items-center">
                    <div className="text-center">
                      <div className="bg-blue-500 text-white rounded-full w-16 h-16 flex items-center justify-center mb-2 mx-auto">
                        <span className="text-sm font-bold">Input</span>
                      </div>
                      <p className="text-xs">Capa de Entrada</p>
                      <p className="text-xs text-gray-600">Características (X)</p>
                    </div>

                    <div className="flex-1 flex justify-center gap-8">
                      <div className="text-center">
                        <div className="flex flex-col gap-2">
                          {[1,2,3,4].map(i => (
                            <div key={i} className="bg-purple-500 text-white rounded-full w-12 h-12 flex items-center justify-center">
                              <span className="text-xs">H{i}</span>
                            </div>
                          ))}
                        </div>
                        <p className="text-xs mt-2">Capa Oculta 1</p>
                      </div>

                      <div className="text-center">
                        <div className="flex flex-col gap-2">
                          {[1,2,3,4].map(i => (
                            <div key={i} className="bg-purple-600 text-white rounded-full w-12 h-12 flex items-center justify-center">
                              <span className="text-xs">H{i}</span>
                            </div>
                          ))}
                        </div>
                        <p className="text-xs mt-2">Capa Oculta 2</p>
                      </div>
                    </div>

                    <div className="text-center">
                      <div className="bg-green-500 text-white rounded-full w-16 h-16 flex items-center justify-center mb-2 mx-auto">
                        <span className="text-sm font-bold">Output</span>
                      </div>
                      <p className="text-xs">Capa de Salida</p>
                      <p className="text-xs text-gray-600">Predicción (Ŷ)</p>
                    </div>
                  </div>
                </div>

                <div className="grid md:grid-cols-3 gap-4 mb-6">
                  <div className="bg-blue-50 p-4 rounded-lg">
                    <h3 className="font-bold text-blue-900 mb-2">📥 Capa de Entrada</h3>
                    <ul className="text-sm space-y-1">
                      <li>• Recibe las características (features)</li>
                      <li>• Número de neuronas = dimensión del input</li>
                      <li>• No aplica transformación</li>
                      <li><strong>Ejemplo:</strong> 50 variables financieras → 50 neuronas</li>
                    </ul>
                  </div>

                  <div className="bg-purple-50 p-4 rounded-lg">
                    <h3 className="font-bold text-purple-900 mb-2">🧠 Capas Ocultas</h3>
                    <ul className="text-sm space-y-1">
                      <li>• Extraen patrones y abstracciones</li>
                      <li>• Cada capa aprende representaciones</li>
                      <li>• Más profundidad = más complejidad</li>
                      <li><strong>Ejemplo:</strong> 2-4 capas de 128 neuronas</li>
                    </ul>
                  </div>

                  <div className="bg-green-50 p-4 rounded-lg">
                    <h3 className="font-bold text-green-900 mb-2">📤 Capa de Salida</h3>
                    <ul className="text-sm space-y-1">
                      <li>• Produce la predicción final</li>
                      <li>• Regresión: 1 neurona (precio)</li>
                      <li>• Clasificación: K neuronas (clases)</li>
                      <li><strong>Ejemplo:</strong> Subida/Bajada → 2 neuronas + Softmax</li>
                    </ul>
                  </div>
                </div>

                <div className="bg-gray-50 p-6 rounded-lg">
                  <h3 className="font-bold text-gray-800 mb-4">🎯 Hiperparámetros de Arquitectura</h3>
                  <div className="grid md:grid-cols-2 gap-4 text-sm">
                    <div>
                      <p className="font-semibold mb-1">Profundidad (# de capas ocultas)</p>
                      <p className="text-gray-600">Más capas → Aprenden jerarquías más complejas</p>
                      <p className="text-xs mt-1 text-indigo-600">Redes poco profundas: 1-2 capas | Profundas: 10+ capas</p>
                    </div>
                    <div>
                      <p className="font-semibold mb-1">Anchura (# de neuronas por capa)</p>
                      <p className="text-gray-600">Más neuronas → Mayor capacidad de representación</p>
                      <p className="text-xs mt-1 text-indigo-600">Típico: 64, 128, 256, 512 neuronas</p>
                    </div>
                  </div>
                </div>

                <div className="mt-4 bg-yellow-50 border-l-4 border-yellow-500 p-4">
                  <p className="text-sm">
                    <strong>💡 Trade-off:</strong> Redes más grandes tienen mayor capacidad de aprendizaje 
                    pero requieren más datos, más tiempo de entrenamiento y son más propensas al overfitting.
                  </p>
                </div>
              </div>
            )}
          </div>
        </div>

        <footer className="bg-white rounded-lg shadow-lg p-4 text-center text-sm text-gray-600">
          Material didáctico - Sesión 1: Introducción a Redes Neuronales y Aplicaciones Financieras
        </footer>
      </div>
    </div>
  );
};

export default NeuralNetworksIntro;