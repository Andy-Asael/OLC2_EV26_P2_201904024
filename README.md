# AgroMind

Simulador local de riego para un cultivo virtual de papa. Proyecto 2 de Organización de Lenguajes y Compiladores 2, Escuela de Vacaciones de diciembre de 2026.

## Requisitos

Python 3.10 o posterior. El simulador y el entrenamiento usan la biblioteca estándar. Las gráficas en PDF usan ReportLab.

## Aplicación local

Instalá las dependencias y abrí AgroMind desde la raíz del repositorio.

```powershell
python -m pip install -r requirements.txt
python -m agromind web
```

Abrí [http://127.0.0.1:8000](http://127.0.0.1:8000). La vista **Simulación** carga los modelos de la entrega y permite avanzar por día o completar una temporada. El botón **Exportar CSV** descarga la traza diaria con estado, clima, riego, resultados y condición terminal.

En **Entrenamiento** podés ajustar los hiperparámetros, ver el progreso y descargar el JSON y el CSV. Usá **Cargar modelo** para reemplazar la tabla Q de un agente en la aplicación. Reiniciá una temporada para aplicar la política recién cargada o entrenada.

En **Evaluación** podés comparar los cinco agentes con las 100 semillas de prueba y descargar el resumen, el detalle de temporadas y las gráficas. Los archivos de la interfaz se descargan desde el navegador. Para usar otro puerto, ejecutá `python -m agromind web --port 8001`.

| Manual | Contenido |
| --- | --- |
| [Manual_Tecnico_AgroMind.md](docs/Manual_Tecnico_AgroMind.md) | Arquitectura, ecuaciones, pruebas, resultados y capturas de la aplicación. |
| [Manual_Usuario_AgroMind.md](docs/Manual_Usuario_AgroMind.md) | Instalación, simulación, entrenamiento, carga y evaluación con capturas. |

## Verificar el simulador

Ejecutá este comando desde la raíz del repositorio.

```powershell
python -m unittest discover -s tests -v
```

Las pruebas verifican el registro de tres días del enunciado, las semillas climáticas, los cambios de fase, los límites de humedad y salud, la discretización y el final de una temporada.

| Día | Clima | Riego | Humedad | Salud | Crecimiento | Agua acumulada | Recompensa del día | Recompensa acumulada |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Soleado | 0 mm | 42 | 81 | 1 | 0 mm | 4 | 4 |
| 2 | Nublado | 10 mm | 47 | 84 | 3 | 10 mm | 5 | 9 |
| 3 | Lluvia ligera | 0 mm | 49 | 87 | 5 | 10 mm | 7 | 16 |

## Ejecutar una temporada con riego por umbral

```python
from agromind.baselines import threshold_policy
from agromind.environment import Season

season = Season(seed=200_000)
while (observation := season.observation) is not None:
    season.step(threshold_policy(observation))

print(season.metrics)
```

`Season.observation` expone el clima del día actual. El agente puede leer el estado discreto `(fase, nivel_humedad, clima, nivel_salud)` mediante `observation.state`. Cada llamada a `step` devuelve las métricas del día, la recompensa y la siguiente observación. La temporada termina al completar el día 90 o cuando la salud llega a cero.

## Entrenar y cargar tablas Q

Ejecutá los comandos desde la raíz del repositorio. Cada entrenamiento guarda su modelo y su CSV de episodios en una carpeta nueva bajo `salidas/`.

```powershell
python -m agromind train q-learning
python -m agromind train sarsa
python -m agromind simulate salidas/sarsa/agente.json --seed 123456
```

El entrenamiento usa 2,000 episodios por defecto, con semillas climáticas iguales al índice del episodio desde cero. La exploración usa un generador propio con semilla 42. Podés elegir otra carpeta y configurar los hiperparámetros con los argumentos del comando.

```powershell
python -m agromind train sarsa --alpha 0.2 --gamma 0.95 --epsilon-start 1 --epsilon-min 0.05 --epsilon-decay 0.995 --episodes 2000 --agent-seed 42 --output salidas/sarsa-alpha-02
```

El CSV incluye la configuración, las semillas, el valor de ε y las métricas de cada episodio. `simulate` carga una tabla guardada, elige la acción de mayor Q y resuelve empates con el menor código.

### Formato de `agente.json`

La versión 1 guarda la configuración y 240 filas ordenadas por `(fase, nivel_humedad, clima, nivel_salud)`. Cada fila tiene cuatro columnas Q, una por acción en orden de código `0, 1, 2, 3`, equivalentes a `0, 5, 10, 15 mm`.

| Componente | Valores por código, desde cero |
| --- | --- |
| Fase | Días 1–30, 31–60, 61–90 |
| Humedad | 0–29, 30–44, 45–75, 76–85, 86–100 |
| Clima | Soleado, nublado, lluvia ligera, lluvia fuerte |
| Salud | 1–24, 25–49, 50–69, 70–100 |

## Reproducir el experimento

Instalá la dependencia de gráficas y ejecutá estos comandos desde la raíz del repositorio.

```powershell
python -m pip install -r requirements.txt
python -m agromind experiment --output salidas/experimento
python -m agromind evaluate --output salidas/evaluacion
```

`experiment` entrena tres configuraciones por algoritmo. Todas usan 2,000 episodios y semilla del agente 42 por defecto. El decaimiento de ε es 0.995 por episodio desde 1.0 hasta un mínimo de 0.05.

| Configuración | Alfa | Gamma |
| --- | ---: | ---: |
| Inicial | 0.10 | 0.95 |
| Alfa 0.20 | 0.20 | 0.95 |
| Gamma 0.90 | 0.10 | 0.90 |

Cada política se valida con las semillas climáticas 100000 a 100099. Se elige la mayor recompensa promedio de cada algoritmo. Si dos configuraciones empatan, se elige la que se probó primero. La prueba final ejecuta las dos elegidas y los tres agentes de referencia con las semillas 200000 a 200099.

`evaluate` carga los dos modelos de `evidencia/modelos/` y ejecuta la prueba final. Podés cargar otros modelos mediante `--q-learning` y `--sarsa`. Usá una carpeta de salida nueva para cada corrida.

### Evidencia de la corrida

| Ruta en `evidencia/` | Contenido |
| --- | --- |
| `entrenamiento.csv` | 12,000 episodios con configuración, semillas, ε y métricas. |
| `validacion.csv` y `validacion_temporadas.csv` | Promedios de las seis configuraciones y las 600 temporadas. La columna `selected` identifica las dos elegidas. |
| `prueba_final.csv` y `prueba_temporadas.csv` | Promedios de los cinco agentes y las 500 temporadas de prueba. |
| `modelos/` | Configuración, esquema y tabla Q del mejor modelo de cada algoritmo. |
| `graficas/` | Curvas de entrenamiento, comparación de validación y métricas de prueba en PDF. |

La configuración inicial obtuvo las mayores recompensas de validación. Q-Learning alcanzó 479.195 y SARSA 479.168. Los cambios de alfa y gamma redujeron el riego promedio entre 1 y 6 mm, con menos crecimiento y 100 % de supervivencia en validación.

| Agente | Recompensa | Crecimiento | Salud final | Riego (mm) | Supervivencia | Días óptimos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q-Learning | 477.80 | 173.50 | 99.88 | 370.20 | 100 % | 83.72 |
| SARSA | 476.45 | 173.21 | 99.78 | 371.25 | 100 % | 83.39 |
| Aleatorio | -185.47 | 22.83 | 0.00 | 249.45 | 0 % | 7.60 |
| Riego fijo | -18.47 | 72.65 | 19.28 | 319.95 | 28 % | 27.16 |
| Riego por umbral | 378.30 | 143.32 | 100.00 | 361.90 | 100 % | 53.32 |

En prueba, los dos agentes entrenados y el riego por umbral alcanzaron 100 % de supervivencia. Q-Learning y SARSA lograron unos 30 puntos más de crecimiento con 8.30 y 9.35 mm más de riego, respectivamente. Las temporadas del agente aleatorio duraron en promedio 32.36 días y las de riego fijo 63.99. Esa diferencia de duración ayuda a interpretar su menor consumo acumulado.
