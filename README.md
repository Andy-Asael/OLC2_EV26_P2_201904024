# AgroMind

Simulador local de riego para un cultivo virtual de papa. Proyecto 2 de Organización de Lenguajes y Compiladores 2, Escuela de Vacaciones de diciembre de 2026.

## Requisitos

Python 3.10 o posterior. El simulador, las estrategias de referencia y sus pruebas usan la biblioteca estándar.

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
