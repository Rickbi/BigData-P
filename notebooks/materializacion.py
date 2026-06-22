import findspark
findspark.init()
from pyspark.sql import SparkSession
from pyspark.sql.functions import col

from carga_y_preprocesamiento import (
    renombrar_Ssocial,
    renombrar_educacion,
    limpiar_educacion,
    limpiar_Ssocial,
    normalizar_llaves,
    cargar_DataFrame,
    generate_embedding,
    get_indice_escolaridad,
    get_pobreza_dominante,
    juntar
)

from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def write_postgreql(df, tablename="Proyecto"):
    df.write \
        .format("jdbc") \
        .option("url", "jdbc:postgresql://postgres:5432/sparkdb") \
        .option("dbtable", tablename) \
        .option("user", "sparkuser") \
        .option("password", "sparkpassword") \
        .mode("overwrite") \
        .save()


def write_embedding(df, mapping):
    df.write \
        .format("org.elasticsearch.spark.sql") \
        .option("es.nodes", "elasticsearch") \
        .option("es.port", "9200") \
        .option("es.net.ssl", "false") \
        .option("es.nodes.wan.only", "false") \
        .option("es.resource", mapping) \
        .mode("append") \
        .save()


def main():
    spark = (
        SparkSession.builder
        .appName("Project")
        .config("spark.jars", "/opt/venv/lib/python3.10/site-packages/pyspark/jars/elasticsearch-spark-30_2.12-8.14.3.jar,/opt/venv/lib/python3.10/site-packages/pyspark/jars/postgresql-42.7.3.jar")
        .config("spark.es.nodes", "elasticsearch")
        .config("spark.es.port", "9200")
        .config("spark.es.nodes.wan.only", "false")
        .config("spark.es.net.ssl", "false")
        .getOrCreate()
    )

    data_Ssocial = cargar_DataFrame(spark, str(DATA / "SS-x-Vivienda_21-8-24_mod.json"))
    data_Ssocial = renombrar_Ssocial(data_Ssocial)
    data_Ssocial = limpiar_Ssocial(data_Ssocial)
    data_Ssocial = normalizar_llaves(data_Ssocial)
    data_Ssocial_agr = get_pobreza_dominante(data_Ssocial)
    
    data_educacion = cargar_DataFrame(spark, str(DATA / "Svivienda-x-educacion_2023.json"))
    data_educacion = renombrar_educacion(data_educacion)
    data_educacion = limpiar_educacion(data_educacion)
    data_educacion = normalizar_llaves(data_educacion)
    data_educacion_agr = get_indice_escolaridad( data_educacion )
    
    df = juntar(data_Ssocial_agr, data_educacion_agr)
    data_vectores = data_Ssocial.withColumn("embedding", generate_embedding(col("descripcion")))

    write_postgreql(data_Ssocial, tablename="Ssocial")
    write_postgreql(data_educacion, tablename="Educacion")
    write_postgreql(data_Ssocial_agr, tablename="Ssocial_agg")
    write_postgreql(data_educacion_agr, tablename="Educacion_agg")
    write_postgreql(df, tablename="Proyecto")
    
    write_embedding(data_vectores.drop("embedding"), "viviendas-keyword-000001")
    write_embedding(data_Ssocial, "viviendas-keyword-000002")
    write_embedding(data_educacion, "viviendas-keyword-000003")
    write_embedding(df, "viviendas-keyword-000004")
    write_embedding(data_vectores, "viviendas-vec-000001")
    

if __name__ == "__main__":
    main()

