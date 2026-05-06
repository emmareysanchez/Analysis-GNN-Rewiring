# Analyzing the Squashing-Smoothing Trade-off in GNNs through Budget-Variable Edge Rewiring

Este repositorio contiene la implementación y el estudio empírico sobre cómo el **rewiring** (re-cableado) de grafos afecta el flujo de información en las Redes Neuronales de Grafos (GNNs). El proyecto caracteriza el compromiso fundamental entre dos patologías estructurales antagónicas: el **over-squashing** (la información de nodos lejanos no llega al objetivo) y el **over-smoothing** (los embeddings de los nodos colapsan a representaciones indistinguibles).

## 📌 Resumen del Proyecto

El rewiring de grafos se propone habitualmente para mitigar el over-squashing reduciendo el diámetro efectivo del grafo. Sin embargo, las aristas adicionales pueden inducir over-smoothing como efecto secundario. Mediante un **barrido paramétrico de presupuesto** (`budget_frac ∈ {0.0, 0.25, 0.75, 1.5}`), identificamos tres regímenes diferenciados según la topología del grafo:

1. **Régimen dominado por squashing (RingTransfer):** el rewiring es **esencial**. K-hop con `b=0.25` rescata el modelo de chance (0.15) a 0.72 de accuracy, alcanzando precisión perfecta en `b=0.75`. La estructura del rewiring importa: K-hop logra con 5 aristas extra lo que Random no consigue ni con 30.

2. **Régimen dominado por smoothing (Cora):** cualquier rewiring **degrada** el rendimiento. La topología natural del grafo de citas ya contiene la información relevante a distancias cortas; añadir aristas solo introduce ruido. La métrica MAD cae monotónicamente con el budget, evidenciando el over-smoothing inducido. K-hop es la estrategia menos perjudicial.

3. **Régimen mixto con pooling potente (MNIST Superpixels):** el rewiring es prácticamente neutro. El `global_max_pool` rescata la accuracy incluso cuando los embeddings colapsan (MAD ≈ 0.001 con `b=1.5`), pero no aporta mejora consistente sobre Baseline.

**Conclusión principal:** el rewiring beneficia a las GNNs **solo cuando existe over-squashing real**; en otros regímenes, el coste del over-smoothing inducido domina el beneficio.

## 🛠️ Características Técnicas

- **Arquitecturas:** GAT (Graph Attention Networks) configurable por número de capas, heads y dimensión oculta. Dos variantes:
  - `GAT` para clasificación a nivel de nodo (RingTransfer, Cora).
  - `GATGraphLevel` con BatchNorm + pooling combinado mean⊕max para clasificación a nivel de grafo (MNIST).

- **Estrategias de Rewiring** parametrizadas por presupuesto (`budget_frac` = fracción de aristas extra a añadir):
  - **Baseline:** sin modificación (control).
  - **Random:** aristas aleatorias entre pares no conectados.
  - **K-hop:** aristas entre los pares más lejanos (top-budget por distancia hop descendente).
  - **FeatureSim:** aristas entre pares con mayor similitud coseno de features.

- **Métricas de Diagnóstico Avanzadas:**
  - **Jacobian Norms** agrupados por distancia hop, como proxy directo de over-squashing (decay exponencial = squashing).
  - **MAD (Mean Average Distance)** sobre embeddings de la penúltima capa, proxy global de over-smoothing.
  - **Dirichlet Energy** sobre aristas, proxy local de over-smoothing.
  - **GNNExplainer (Fidelity+/-, Sparsity, Permutation Test)** como métricas secundarias de explicabilidad.

## 🚀 Estructura del Repositorio

- `main.py` — orquestador del sweep experimental `(dataset × strategy × budget)`. Genera CSV, JSON y todas las figuras.
- `models.py` — arquitecturas `GAT` y `GATGraphLevel`, extracción de embeddings y attention weights.
- `rewiring.py` — implementación de las cuatro estrategias parametrizadas por presupuesto, con BFS / Floyd-Warshall según el tamaño del grafo.
- `metrics.py` — cálculo de Jacobian por distancia, MAD, Dirichlet energy, Fidelity+/- y permutation test.
- `datasets.py` — cargadores para RingTransfer (sintético), Cora (Planetoid) y MNIST Superpixels.
- `train.py` — bucles de entrenamiento para los tres modos (single-graph, multi-graph, graph-level) con detección automática de device.
- `visualize.py` — generación de las figuras: curvas de trade-off, frontera de Pareto, resumen cross-dataset y mapas de atención.

## 📊 Resultados Visuales

El proyecto genera automáticamente:

- **Curvas de trade-off** (`tradeoff_<dataset>.png`): panel 4-subplot con accuracy, MAD, Jacobian vs budget, y scatter MAD↔accuracy coloreado por budget.
- **Frontera de Pareto** (`pareto_<dataset>.png`): scatter (Jacobian, MAD) coloreado por accuracy. La esquina superior-derecha es el régimen óptimo.
- **Resumen cross-dataset** (`summary.png`): mejor accuracy por estrategia × dataset, vista panorámica del experimento.
- **Mapas de atención** opcionales con resaltado en cyan de las aristas artificiales añadidas por el rewiring.

## 💻 Uso Rápido

Sweep completo de experimentos (3 datasets × 4 estrategias × 4 budgets = 48 runs):

```bash
python main.py --datasets ring cora mnist
```

Subset de datasets:

```bash
python main.py --datasets ring cora
```

Prueba rápida (menos epochs, 2 budgets):

```bash
python main.py --quick
```

Sin logs por epoch:

```bash
python main.py --quiet
```

## 📦 Dependencias

- `torch >= 2.0`
- `torch-geometric >= 2.4`
- `numpy`, `pandas`, `matplotlib`, `seaborn`

Los datasets (Cora y MNIST Superpixels) se descargan automáticamente la primera vez en `./data/`.

## 📁 Outputs

Tras ejecutar el sweep se generan en `results/`:

```
results/
├── trade_off.csv             # tabla principal de resultados
├── trade_off_full.json       # con jacobian_by_dist desglosado
├── tradeoff_ring.png
├── tradeoff_cora.png
├── tradeoff_mnist.png
├── pareto_ring.png
├── pareto_cora.png
├── pareto_mnist.png
└── summary.png
```

## ⚠️ Consideraciones

- Los resultados reportados corresponden a una única ejecución por configuración. La varianza por inicialización aleatoria del modelo es de ~3% en Cora y ~5% en MNIST. Para conclusiones estadísticamente robustas, repetir con múltiples seeds y reportar media ± std.
- En sistemas Apple Silicon, MPS está desactivado por incompatibilidad de `scatter_reduce` con PyG; el código corre en CPU. CUDA acelera notablemente el sweep completo (~5x).
