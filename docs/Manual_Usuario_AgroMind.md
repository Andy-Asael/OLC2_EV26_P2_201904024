# Manual de usuario de AgroMind

AgroMind permite simular el riego de una parcela de papa, entrenar agentes Q-Learning y SARSA y comparar su desempeño con tres estrategias de referencia.

## 1. Instalar y abrir AgroMind

Necesitás Python 3.10 o posterior con pip y un navegador actualizado. Abrí PowerShell en la raíz del repositorio y ejecutá los siguientes comandos.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m agromind web
```

Si ya creaste el entorno virtual e instalaste las dependencias, ejecutá el último comando. Abrí [http://127.0.0.1:8000](http://127.0.0.1:8000) y dejá PowerShell abierto mientras usás AgroMind. Para cerrarlo, presioná **Ctrl+C** en esa ventana.

En Linux o macOS podés crear el entorno con `python3 -m venv .venv` y usar `.venv/bin/python` para los comandos de pip y AgroMind. Si necesitás otro puerto, agregá `--port 8001` al comando de inicio y abrí la dirección que muestre la consola.

## 2. Simular una temporada

1. Abrí **Simulación**.
2. Elegí un agente y escribí una semilla climática entera. Pulsá **Reiniciar** para aplicar los cambios y comenzar desde el día 1.
3. Pulsá **Siguiente día** para que el agente tome una decisión. Pulsá **Temporada completa** para ejecutar los días restantes.
4. Revisá la parcela, el clima, la fase y los indicadores de humedad, salud, crecimiento, riego y recompensa.

El día y el clima corresponden a la próxima decisión. **Último riego** y **Última recompensa** muestran qué pasó en el día recién simulado. Al terminar, el estado indica si la temporada se completó o si murió el cultivo.

![Pantalla de Simulación de riego con agente, semilla, controles y métricas](capturas/simulacion.png)

Para probar un paso, usá **Q-Learning** con semilla **123456**, reiniciá y pulsá **Siguiente día**. El día 1 tiene lluvia ligera. La política aplica **0 mm**, obtiene **+7** de recompensa y deja **52 %** de humedad, **83 %** de salud y **2 puntos** de crecimiento.

### Descargar el registro diario

En **Registro diario**, pulsá **Exportar CSV** para guardar `trazabilidad_diaria.csv`. Si avanzaste un solo día, el archivo contiene esa decisión. Si completaste la temporada, contiene todos los días ejecutados.

![Panel del registro diario con días ejecutados y el botón Exportar CSV](capturas/registro-diario.png)

## 3. Entrenar un agente

1. Abrí **Entrenamiento** y elegí **Q-Learning** o **SARSA**.
2. Ajustá los episodios, la semilla, la tasa de aprendizaje, el descuento y la exploración. Podés empezar con los valores que muestra el formulario.
3. Pulsá **Iniciar entrenamiento**. El panel de progreso muestra cuántos episodios terminó, el ε del último episodio y su recompensa.
4. Al llegar a **100 %**, usá **Descargar tabla Q** y **Descargar CSV** para guardar el modelo y el historial.

![Pantalla de Entrenamiento con una corrida SARSA de 2,000 episodios completada](capturas/entrenamiento.png)

## 4. Cargar una tabla Q

Pulsá **Cargar modelo** en la barra superior y seleccioná un JSON que AgroMind haya descargado. Los modelos de la entrega están en [evidencia/modelos/](../evidencia/modelos/). En **Modelos disponibles**, comprobá el algoritmo y los datos de la tabla cargada.

Volvé a **Simulación**, elegí el algoritmo correspondiente y pulsá **Reiniciar** para usar la política cargada.

![Confirmación de carga del modelo SARSA y su origen en Modelos disponibles](capturas/carga-modelo.png)

## 5. Comparar y exportar resultados

1. Abrí **Evaluación** con un modelo Q-Learning y un modelo SARSA disponibles.
2. Pulsá **Evaluar cinco agentes**. AgroMind usa las mismas 100 temporadas para todos.
3. Elegí una métrica en la gráfica y revisá los promedios de los cinco agentes en la tabla.

![Vista de Evaluación con la gráfica de recompensa y los promedios por agente](capturas/evaluacion.png)

| Botón | Archivo | Contenido |
| --- | --- | --- |
| **Resumen CSV** | `prueba_final.csv` | Cinco filas con los promedios por agente. |
| **Temporadas CSV** | `prueba_temporadas.csv` | 500 registros, uno por agente y temporada. |
| **Gráficas PDF** | `prueba_final.pdf` | Gráficas de las métricas de la comparación. |

La carpeta [evidencia/](../evidencia/) contiene los resultados del experimento de entrega. El [manual técnico](Manual_Tecnico_AgroMind.md) explica las reglas del simulador, el protocolo de validación y los resultados.
