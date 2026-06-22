# Proyecto - Big Data

## Construcción y ejecución del contenedor
Para crear todos los contenedores necesarios utilice el siguiente comando:

```bash
docker compose up -d --build
```

El output deberia de verse algo como:
```
 ✔ Network project_elastic  Created
 ✔ Container postgres       Started
 ✔ Container bigdatap1      Started
 ✔ Container elasticsearch  Started
 ✔ Container kibana         Started
```

![Not Found](images/img_01.png)


# Asegúrese de que Elasticsearch y Kibana estan funcionando correctamente

1. [http://127.0.0.1:5601/app/home#/](http://127.0.0.1:5601/app/home#/)

![Not Found](images/img_03.png)

2. [http://127.0.0.1:9200/](http://127.0.0.1:9200/)

![Not Found](images/img_04.png)


# Cargue los templates en Elasticsearch

En Kibana, en Settings → Management → Dev Tools, ejecute los siguientes comandos:

```json
PUT _index_template/viviendas_template
{
  "index_patterns": ["viviendas-vec-*"],
  "template": {
    "settings": {
        "number_of_shards": 1,
        "number_of_replicas": 0
    },
    "mappings": {
      "properties": {
        "Provincia":                  { "type": "keyword" },
        "Canton":                     { "type": "keyword" },
        "Distrito":                   { "type": "keyword" },
        "estado_fisico":              { "type": "keyword" },
        "estado_pobreza":             { "type": "keyword" },
        "recuento_viviendas_Ssocial": { "type": "integer" },
        "descripcion":                { "type": "text" },
        "embedding": {
          "type": "dense_vector",
          "dims": 768,
          "index": true,
          "similarity": "cosine"
        }
      }
    }
  }
}
```

```json
PUT _index_template/viviendas_keyword_template
{
  "index_patterns": ["viviendas-keyword-*"],
  "template": {
    "settings": {
        "number_of_shards": 1,
        "number_of_replicas": 0
    },
    "mappings": {
      "properties": {
        "Provincia":                  { "type": "keyword" },
        "Canton":                     { "type": "keyword" },
        "Distrito":                   { "type": "keyword" },
        "estado_fisico":              { "type": "keyword" },
        "estado_pobreza":             { "type": "keyword" },
        "recuento_viviendas_Ssocial": { "type": "integer" },
        "descripcion":                { "type": "text" }
      }
    }
  }
}
```

![Not Found](images/img_02.png)


# Carga y preprocesamiento de datos
El módulo `carga_y_preprocesamiento.py` implementa las siguientes funcionalidades:

- Carga de archivos JSON mediante Spark.
- Renombrado y normalización de columnas.
- Limpieza de registros inválidos.
- Cálculo del índice de escolaridad.
- Obtención de la pobreza dominante.
- Unión de los conjuntos de datos.
- Generación de embeddings mediante Hugging Face.

Para ejecutar las pruebas unitarias de estas funcionalidades ejecute los siguintes comandos:

```bash
docker exec -it bigdatap1 /bin/bash

source /opt/venv/bin/activate

pytest
```

![Not Found](images/img_08.png)

# Materialización en PostgreSQL y Elasticsearch

El módulo `materializacion.py` realiza las siguientes tareas:

1. Carga los conjuntos de datos originales.
2. Ejecuta el proceso de limpieza y transformación.
3. Genera embeddings utilizando el modelo: `paraphrase-multilingual-mpnet-base-v2`
4. Materializa los datos en PostgreSQL.
5. Materializa los datos en Elasticsearch utilizando dos índices:

- `viviendas-keyword-000001`
- `viviendas-vec-000001`

Para ejecutar el proceso:

Nota: Este proceso puede tardar entre 20 y 40 minutos debido a la generación de embeddings.

```bash
docker exec -it bigdatap1 /bin/bash

source /opt/venv/bin/activate

python notebooks/materializacion.py
```

![Not Found](images/img_07.png)

Verifique la creación de los índices en Kibana:

```
GET viviendas-vec-000001/_count
GET viviendas-keyword-000001/_count
```

![Not Found](images/img_09.png)

## Esquema de PostgreSQL

Tabla principal:

```text
proyecto
├── Provincia
├── Canton
├── Distrito
├── estado_fisico
├── pobreza_dominante
└── indice_escolaridad
```

Tablas de resultados de los modelos:

```text
modelo1
modelo2
```

## Mappings de Elasticsearch

### Índice sin vectores

```text
viviendas-keyword-000001
```

Campos principales:

- Provincia
- Canton
- Distrito
- estado_fisico
- descripcion

### Índice con vectores

```text
viviendas-vec-000001
```

Campos principales:

- Provincia
- Canton
- Distrito
- estado_fisico
- descripcion
- embedding (dense_vector, 768 dimensiones)


## Modelo de predicción

El módulo `modelo_prediccion.py` implementa dos modelos de clasificación:

- Regresión Logística
- Random Forest

Las variables categóricas se transforman mediante:

- StringIndexer
- OneHotEncoder

La variable numérica utilizada es:

- indice_escolaridad

La variable objetivo corresponde a:

- pobreza_dominante

La selección de hiperparámetros se realiza mediante validación cruzada de cinco particiones.

Para ejecutar el entrenamiento:

```bash
docker exec -it bigdatap1 /bin/bash

source /opt/venv/bin/activate

python notebooks/modelo_prediccion.py
```

El resultado esperado mostrará:

- Accuracy de validación.
- Accuracy promedio de validación cruzada.
- Predicciones generadas.
- Escritura de resultados en PostgreSQL.

Las tablas generadas son:

- modelo1
- modelo2

![Not Found](images/img_10.png)

## Análisis de resultados
Ambos modelos se entrenaron con el mismo pipeline de procesamiento de datos, en donde se realizó una indexación de las variables categóricas, One-Hot Encoding y el mismo protocolo de K-Fold Cross Validation, con 5 folds. Se evaluaron sobre el mismo conjunto de validación final y, al tratarse de un problema de clasificación multiclase se escogió como medida de desempeño el accuracy.


| Modelo              | Mejor Accuracy (CV) | Accuracy (Validación) | Accuracy (Entrenamiento) |
|---------------------|---------------------|------------------------|---------------------------|
| Regresión Logística | 0.7404               | 0.7370                  | 0.7395                     |
| Random Forest       | 0.7401               | 0.7597                  | 0.7686                     |

Comparación de desempeño.
La Regresión Logística presenta resultados favorables y un desempeño adecuado al lograr capturar relaciones generales entre las variables y el estado de la pobreza. Sin embargo, al tratarse de un modelo que traza una frontera de decisión de manera lineal, al verse enfrentada a relaciones complejas, como lo son la ubicación geográfica y el nivel educativo, esta se ve altamente limitada con un modelo de predicción no tan acertado. Esto es esperable, ya que se tienen patrones no lineales que el modelo no es capaz de capturar correctamente. 

Entre las características del Random Forest es que este combina múltiples árboles y captura relaciones no lineales e interacciones entre las variables. Esto es útil en modelos con comportamientos más complejos, como es el caso actual, en donde factores decisivos como la ubicación geográfica influyen de manera significativa en la predicción de los modelos. 

El Random Forest supera a la Regresión Logística en el conjunto de validación, mientras que en la validación cruzada ambos modelos presentan valores muy similares. Para ambos modelos se logra observar que su accuracy en el entrenamiento y validación son muy cercanos entre sí por lo que no existe sobreajuste.

Conclusión. El modelo recomendado es el Random Forest (modelo2), por su mayor accuracy sobre el conjunto de validación y su buena generalización.



# Conexión al Notebook de Jupyter

1. Vaya a [http://127.0.0.1:8888/](http://127.0.0.1:8888/)

![Not Found](images/img_05.png)

2. Para obtener el token de autenticación, ejecute el siguiente commando:

```bash
docker compose logs -f bigdatap1  
```

Se deberia ver una respuesta como la siguiente:

```
bigdatap1  |     To access the server, open this file in a browser:
bigdatap1  |         file:///root/.local/share/jupyter/runtime/jpserver-1-open.html
bigdatap1  |     Or copy and paste one of these URLs:
bigdatap1  |         http://681839b60ef7:8888/tree?token=61be9ffc4b3353980ab8194c5773d7d7ca59d025c860af29
bigdatap1  |         http://127.0.0.1:8888/tree?token=61be9ffc4b3353980ab8194c5773d7d7ca59d025c860af29
```

Copie el token, por ejemplo: **61be9ffc4b3353980ab8194c5773d7d7ca59d025c860af29**

![Not Found](images/img_06.png)

3. Comience la sesión en Jupyter Notebook

4. Vaya a notebooks y abra el notebook deseado.



# Búsqueda semántica
Ejecutar las consultas desde el notebook `Busqueda_semantica.ipynb` en la sección "Búsqueda semántica".

Se incluyen:
- Búsqueda tradicional
- Búsqueda vectorial
- Búsqueda híbrida


# Dashboards de Kibana

Los dashboards se exportan desde Kibana en formato .ndjson y se encuentran en el folde `dashboards`.

Para utilizarlos:

1. Acceder a Kibana
2. Ir a Stack Management → Saved Objects
3. Seleccionar Import
4. Cargar el archivo .ndjson

Nota:
Asegúrese de haber ejecutado previamente materializacion.py para que los índices existan.

![Not Found](images/img_11.png)
