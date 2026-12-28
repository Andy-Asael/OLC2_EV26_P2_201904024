# AgroMind

Simulador local de riego para un cultivo virtual de papa. Proyecto 2 de Organización de Lenguajes y Compiladores 2, Escuela de Vacaciones de diciembre de 2026.

## Requisitos

Python 3.10 o posterior. AgroMind usa la biblioteca estándar de Python.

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
