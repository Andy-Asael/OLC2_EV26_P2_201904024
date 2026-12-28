# Manual técnico de AgroMind

AgroMind simula el riego de una parcela de papa. Entrena agentes Q-Learning y SARSA y los compara con tres estrategias de referencia. Es el Proyecto 2 de Organización de Lenguajes y Compiladores 2 de la Escuela de Vacaciones de diciembre de 2026 de la USAC.

## Arquitectura

| Componente | Archivos | Responsabilidad |
| --- | --- | --- |
| Entorno | [environment.py](../agromind/environment.py), [simulation.py](../agromind/simulation.py) | Genera el clima de la temporada, aplica las reglas de cada día y registra las transiciones. |
| Agentes | [baselines.py](../agromind/baselines.py), [learning.py](../agromind/learning.py) | Implementa las estrategias de referencia, la exploración ε-greedy y las actualizaciones de las tablas Q. |
| Experimentos | [experiments.py](../agromind/experiments.py), [evaluation.py](../agromind/evaluation.py) | Entrena las configuraciones, las selecciona con validación y compara los cinco agentes en prueba. |
| Interfaz | [web.py](../agromind/web.py), [local_app.py](../agromind/local_app.py), [static/](../agromind/static/) | Sirve la aplicación por HTTP local y administra la simulación, los modelos y el progreso del entrenamiento. |
| Persistencia y reportes | [persistence.py](../agromind/persistence.py), [reports.py](../agromind/reports.py), [experiment_outputs.py](../agromind/experiment_outputs.py), [charts.py](../agromind/charts.py) | Valida y serializa las tablas Q. Exporta CSV y gráficas comparativas. |

Al avanzar un día, la aplicación consulta la política activa y ejecuta su acción en el entorno. El navegador recibe la nueva observación y las métricas. La escala de las plantas representa el crecimiento acumulado. El entrenamiento corre en segundo plano y el formulario consulta la información del último episodio completado. Cada temporada conserva la política con la que se inició.

![Vista de simulación con Q-Learning en el día 47 y las métricas de la parcela](capturas/simulacion.png)

## Modelo del entorno

Cada temporada comienza en el día 1 con humedad H = 50, salud S = 80, crecimiento G = 0, agua de riego W = 0 y recompensa acumulada = 0. Termina al completar el día 90 o al llegar a S = 0.

| Código | Clima | Probabilidad | Lluvia P (mm) | Pérdida E (puntos) |
| ---: | --- | ---: | ---: | ---: |
| 0 | Soleado | 45 % | 0 | 8 |
| 1 | Nublado | 30 % | 0 | 5 |
| 2 | Lluvia ligera | 15 % | 5 | 3 |
| 3 | Lluvia fuerte | 10 % | 10 | 2 |

Las acciones 0, 1, 2 y 3 aplican 0, 5, 10 y 15 mm de riego, respectivamente. Con una acción `a`, el simulador calcula primero `I = 5a` y `H′ = clip(H + I + P − E, 0, 100)`. Luego calcula `S′ = clip(S + ΔS, 0, 100)` con el intervalo de H′.

| Humedad resultante H′ | Cambio de salud ΔS | Recompensa por humedad |
| --- | ---: | ---: |
| 45–75 | +3 | +5 |
| 30–44 o 76–85 | +1 | +2 |
| 20–29 o 86–95 | −3 | −3 |
| 0–19 o 96–100 | −6 | −8 |

Las reglas de crecimiento se aplican en el orden de la tabla.

| Condición | ΔG |
| --- | ---: |
| S′ = 0 | 0 |
| 45 ≤ H′ ≤ 75 y S′ ≥ 70 | 2 |
| 30 ≤ H′ ≤ 85 y S′ ≥ 40 | 1 |
| Cualquier otro caso con S′ > 0 | 0.2 |

El agua acumulada suma únicamente `I`. La recompensa diaria suma la recompensa por humedad y el cambio efectivo de salud, y descuenta `I / 5`. El aporte de salud es +2 cuando sube, 0 cuando se mantiene y −2 cuando baja.

El bono terminal se agrega una sola vez. Si S′ = 0, el bono es −30, incluso en el día 90. Si el cultivo sobrevive al día 90, el bono es `20 + 0.5 × G final`. Durante el resto de la temporada, el bono es 0.

### Prueba de tres días

| Día | Clima | Riego (mm) | Humedad | Salud | Crecimiento | Riego acumulado (mm) | Recompensa del paso | Recompensa acumulada |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Soleado | 0 | 42 | 81 | 1 | 0 | 4 | 4 |
| 2 | Nublado | 10 | 47 | 84 | 3 | 10 | 5 | 9 |
| 3 | Lluvia ligera | 0 | 49 | 87 | 5 | 10 | 7 | 16 |

![Registro diario de una temporada completa con los valores resultantes y la recompensa terminal](capturas/registro-diario.png)

## Representación del estado y aprendizaje

El estado se ordena como `(fase, nivel_humedad, clima, nivel_salud)`. Existen 240 estados posibles y cuatro acciones por estado. La tabla Q inicial contiene 960 ceros.

| Componente | Códigos |
| --- | --- |
| Fase | 0 para los días 1–30, 1 para los días 31–60 y 2 para los días 61–90. |
| Humedad | 0 para 0–29, 1 para 30–44, 2 para 45–75, 3 para 76–85 y 4 para 86–100. |
| Clima | 0 soleado, 1 nublado, 2 lluvia ligera y 3 lluvia fuerte. |
| Salud | 0 para 1–24, 1 para 25–49, 2 para 50–69 y 3 para 70–100. Salud 0 indica término. |

Con probabilidad ε, el agente explora con una acción uniforme. En los demás pasos, elige la acción de mayor Q. Durante la evaluación, ε vale 0 y los empates se resuelven a favor del menor código de acción.

| Algoritmo | Objetivo para el paso no terminal |
| --- | --- |
| Q-Learning | `r + γ × max Q(s′, a′)`. La siguiente acción se elige después de actualizar. |
| SARSA | `r + γ × Q(s′, a′)`. Se elige `a′` con ε-greedy y se ejecuta esa misma acción en el paso siguiente. |

Los dos algoritmos actualizan `Q(s, a) ← Q(s, a) + α × (objetivo − Q(s, a))`. En un paso terminal, el objetivo es la recompensa del paso. Con Q inicial 2, recompensa 5, α = 0.1 y γ = 0.95, el ejemplo del enunciado produce 2.87 para Q-Learning y 2.68 para SARSA. Con una recompensa terminal de −40, ambos producen −2.2.

| Estrategia de referencia | Regla de decisión |
| --- | --- |
| Aleatorio | Selecciona una de las cuatro acciones de manera uniforme. |
| Riego fijo | Aplica 5 mm todos los días. |
| Riego por umbral | Aplica 10 mm con humedad exacta menor de 45. Con humedad de 45 o más, aplica 0 mm. |

## Entrenamiento y selección

El entrenamiento genera 90 climas con `random.Random(semilla).choices` y los pesos 45, 30, 15 y 10 en el orden de códigos 0 a 3. La exploración usa un generador separado. El agente aleatorio usa `semilla climática + 300000` durante la comparación.

| Etapa | Semillas climáticas | Uso |
| --- | --- | --- |
| Entrenamiento | 0–1999 en la corrida de entrega | Cada semilla coincide con el índice del episodio. Se entrenaron seis configuraciones con semilla del agente 42. |
| Validación | 100000–100099 | Compara las configuraciones y elige la mayor recompensa promedio por algoritmo. |
| Prueba final | 200000–200099 | Evalúa los dos modelos seleccionados y las tres estrategias de referencia. |

La configuración inicial usa α = 0.10, γ = 0.95, ε inicial = 1.0, ε mínimo = 0.05 y decaimiento = 0.995. Las alternativas varían α a 0.20 o γ a 0.90. Después de cada episodio se aplica `ε = max(ε mínimo, ε × decaimiento)`.

| Agente | Configuración | Recompensa de validación | Crecimiento | Riego (mm) | Supervivencia |
| --- | --- | ---: | ---: | ---: | ---: |
| Q-Learning | Inicial, seleccionada | 479.195 | 173.89 | 369.15 | 100 % |
| Q-Learning | Alfa 0.20 | 463.939 | 168.94 | 367.90 | 100 % |
| Q-Learning | Gamma 0.90 | 467.847 | 170.19 | 368.15 | 100 % |
| SARSA | Inicial, seleccionada | 479.168 | 173.82 | 369.35 | 100 % |
| SARSA | Alfa 0.20 | 436.275 | 160.57 | 363.35 | 100 % |
| SARSA | Gamma 0.90 | 460.148 | 167.74 | 364.90 | 100 % |

Las variantes probaron ajustes de aprendizaje y descuento. Usaron entre 1 y 6 mm menos de agua en promedio en validación y obtuvieron menor crecimiento. La configuración inicial logró la mayor recompensa en ambos algoritmos.

![Entrenamiento SARSA completado con los hiperparámetros, el progreso y las descargas](capturas/entrenamiento.png)

## Evaluación de la entrega

| Agente | Recompensa | Crecimiento | Salud final | Riego (mm) | Supervivencia | Días óptimos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q-Learning | 477.80 | 173.50 | 99.88 | 370.20 | 100 % | 83.72 |
| SARSA | 476.45 | 173.21 | 99.78 | 371.25 | 100 % | 83.39 |
| Aleatorio | −185.47 | 22.83 | 0.00 | 249.45 | 0 % | 7.60 |
| Riego fijo | −18.47 | 72.65 | 19.28 | 319.95 | 28 % | 27.16 |
| Riego por umbral | 378.30 | 143.32 | 100.00 | 361.90 | 100 % | 53.32 |

Q-Learning y SARSA ganaron unos 30 puntos de crecimiento frente al umbral y usaron 8.30 y 9.35 mm más de riego, respectivamente. Los tres alcanzaron 100 % de supervivencia en las 100 temporadas. Las temporadas del agente aleatorio y del fijo duraron en promedio 32.36 y 63.99 días. Esa duración ayuda a interpretar sus totales de riego más bajos.

![Comparación de la recompensa y la tabla de resultados de los cinco agentes](capturas/evaluacion.png)

## Persistencia y trazabilidad

El JSON del agente guarda la versión del formato, el orden y las dimensiones del estado, las acciones en mm, los hiperparámetros, la semilla del agente y las 240 filas Q en orden lexicográfico. Cada fila tiene una columna por código de acción, del 0 al 3.

| Salida | Evidencia o acceso |
| --- | --- |
| 12,000 episodios de entrenamiento de la entrega | [entrenamiento.csv](../evidencia/entrenamiento.csv) y [curvas de recompensa](../evidencia/graficas/entrenamiento.pdf). |
| Validación de seis corridas | [validacion.csv](../evidencia/validacion.csv), [validacion_temporadas.csv](../evidencia/validacion_temporadas.csv) y [gráfica de validación](../evidencia/graficas/validacion.pdf). |
| Tablas seleccionadas | [q-learning.json](../evidencia/modelos/q-learning.json) y [sarsa.json](../evidencia/modelos/sarsa.json). |
| 500 temporadas de prueba | [prueba_final.csv](../evidencia/prueba_final.csv), [prueba_temporadas.csv](../evidencia/prueba_temporadas.csv) y [gráficas comparativas](../evidencia/graficas/prueba_final.pdf). |
| Registro diario | **Exportar CSV** en Simulación descarga `trazabilidad_diaria.csv`. |

La traza diaria registra el agente, la semilla, el día, el estado antes de la acción, el clima, el código de riego y los milímetros aplicados. También guarda la humedad y salud resultantes, el crecimiento y agua acumulados, la recompensa diaria, el bono, la recompensa del paso, el total de recompensa y la condición de término.

## Reproducción y pruebas

Ejecutá los siguientes comandos desde la raíz del repositorio.

```powershell
python -m pip install -r requirements.txt
python -m agromind experiment --output salidas/experimento
python -m agromind evaluate --output salidas/evaluacion
python -m unittest discover -s tests -v
```

Las 27 pruebas verifican la secuencia de tres días, los rangos, las semillas, los terminales, las actualizaciones de ambas tablas Q, la selección en validación, la carga de modelos, la trazabilidad y la coincidencia de los CSV al volver a evaluar. El [manual de usuario](Manual_Usuario_AgroMind.md) describe cómo usar la interfaz local.
