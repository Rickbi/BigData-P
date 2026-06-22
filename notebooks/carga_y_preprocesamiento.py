import pandas as pd
from os.path import join
from pyspark.sql import Window
from pyspark.sql.types import ArrayType, FloatType
from pyspark.sql.functions import (
    col,
    trim,
    upper,
    when,
    sum,
    row_number,
    pandas_udf,
    desc
)

from sentence_transformers import SentenceTransformer
_model = [None]


@pandas_udf(ArrayType(FloatType()))
def generate_embedding(texts: pd.Series) -> pd.Series:
    if _model[0] is None:
        from sentence_transformers import SentenceTransformer
        _model[0] = SentenceTransformer("paraphrase-multilingual-mpnet-base-v2")
    
    clean_texts = texts.fillna("").astype(str).tolist()
    embeddings = _model[0].encode(
        clean_texts,
        normalize_embeddings=True,
        show_progress_bar=False
    )
    return pd.Series([vector.tolist() for vector in embeddings])


def cargar_DataFrame(spark_session, path):
    return spark_session.read.option("multiline", "true").json(path)


def renombrar_Ssocial(df):
    return df\
        .withColumnRenamed("Estado Pobreza", "estado_pobreza")\
        .withColumnRenamed("snb001_estadoFisVivienda", "estado_fisico")\
        .withColumnRenamed("Recuento de snb001_id_vivienda", "recuento_viviendas_Ssocial")


def limpiar_Ssocial(df):
    return df\
        .filter(col("Provincia") != "PROVINCIA NO ESPECIFICADA")\
        .filter(col("Canton") != "CANTON NO ESPECIFICADO")\
        .filter(col("Distrito") != "DISTRITO NO ESPECIFICADO")\
        .filter(col("estado_pobreza") != "Por investigar")
    

def renombrar_educacion(df):
    return df\
        .withColumnRenamed("Nivel Educativo", "nivel_educativo")\
        .withColumnRenamed("snb001_estadoFisVivienda", "estado_fisico")\
        .withColumnRenamed("DistinctCountsnb001_id_vivienda", "recuento_viviendas_educacion")


def limpiar_educacion(df):
    return df\
        .filter(col("Provincia") != "PROVINCIA NO ESPECIFICADA")\
        .filter(col("Canton") != "CANTON NO ESPECIFICADO")\
        .filter(col("Distrito") != "DISTRITO NO ESPECIFICADO")\
        .filter(col("IsGrandTotalRowTotal") != "True")\
        .filter((col("nivel_educativo").isNotNull()) & (trim(col("nivel_educativo")) != ""))\
        .filter((col("nivel_educativo") != "DESCONOCIDO"))\
        .filter(trim(col("Distrito")) != "")\
        .select("Provincia", "Canton", "Distrito", "estado_fisico",
            "nivel_educativo", "recuento_viviendas_educacion")


def normalizar_llaves(df):
    for c in ("Provincia", "Canton", "Distrito"):
        df = df.withColumn(c, upper(trim(col(c))))
    return df


def get_indice_escolaridad(df):
    nivel = upper(col("nivel_educativo"))
    peso = when(nivel.contains("NINGUNA"), 0)\
           .when(nivel.contains("PREESCOLAR"), 0)\
           .when(nivel.contains("PRIMARIA"), 1)\
           .when(nivel.contains("SECUNDARIA"), 2)\
           .when(nivel.contains("PARAUNIVERSITARIA"), 3)\
           .when(nivel.contains("UNIVERSITARIA"), 4)\
           .otherwise(None)
    
    return df.withColumn("peso", peso)\
        .filter(col("peso").isNotNull())\
        .groupBy("Provincia", "Canton", "Distrito", "estado_fisico")\
        .agg(  (sum(col("peso") * col("recuento_viviendas_educacion")) / sum("recuento_viviendas_educacion")).alias("indice_escolaridad")  )


def get_pobreza_dominante(df):
    w = Window.partitionBy("Provincia", "Canton", "Distrito", "estado_fisico") \
              .orderBy(desc("recuento_viviendas_Ssocial"), col("estado_pobreza"))
    
    return df.filter(col("estado_pobreza") != "Por investigar")\
        .filter(col("estado_pobreza") != "Vulnerable")\
        .withColumn("rank", row_number().over(w))\
        .filter(col("rank") == 1)\
        .select("Provincia", "Canton", "Distrito", "estado_fisico", col("estado_pobreza").alias("pobreza_dominante"))


def juntar(df1, df2):
    return df1.join(df2, on=["Provincia", "Canton", "Distrito", "estado_fisico"], how="left")\
        .filter(col("indice_escolaridad").isNotNull())

