# =========================================================
# Imports
# =========================================================
import sys
import pytest

from pathlib import Path
from pyspark.sql.functions import (
    col,
    size
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from notebooks.carga_y_preprocesamiento import (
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


# =========================================================
# Load function tests
# =========================================================


def test_renombrar_Ssocial(spark_session):
    test_data = [
        ("No Pobre", "Bueno", 100)
    ]

    test_columnas = [
        "Estado Pobreza",
        "snb001_estadoFisVivienda",
        "Recuento de snb001_id_vivienda"
    ]
    
    test_df  = spark_session.createDataFrame(test_data, test_columnas)
    test_df1 = renombrar_Ssocial(test_df)
    columnas = ["estado_pobreza", "estado_fisico", "recuento_viviendas_Ssocial"]
    assert test_df1.columns == columnas
    assert test_df1.filter("estado_pobreza = 'No Pobre'").count() == 1
    assert test_df1.filter("estado_fisico = 'Bueno'").count() == 1
    assert test_df1.filter("recuento_viviendas_Ssocial = 100").count() == 1



def test_limpiar_Ssocial(spark_session):
    test_data = [
        ("PROVINCIA NO ESPECIFICADA", "CENTRAL", "CATEDRAL", "No Pobre"),
        ("SJ", "CANTON NO ESPECIFICADO", "CATEDRAL", "No Pobre"),
        ("SJ", "CENTRAL", "DISTRITO NO ESPECIFICADO", "No Pobre"),
        ("SJ", "CENTRAL", "CATEDRAL", "Por investigar"),
        ("SJ", "CENTRAL", "CATEDRAL", "No Pobre"),
    ]

    columnas = ["Provincia", "Canton", "Distrito", "estado_pobreza"]
    df = spark_session.createDataFrame(test_data, columnas)
    df_limpio = limpiar_Ssocial(df)

    assert df_limpio.count() == 1
    row = df_limpio.collect()[0]
    assert row["Provincia"] == "SJ"
    assert row["Canton"] == "CENTRAL"
    assert row["Distrito"] == "CATEDRAL"
    assert row["estado_pobreza"] == "No Pobre"
    

def test_renombrar_educacion(spark_session):
    test_data = [
        ("ENSEÑANZA ESPECIAL", "Bueno", 9)
    ]

    test_columnas = [
        "Nivel Educativo",
        "snb001_estadoFisVivienda",
        "DistinctCountsnb001_id_vivienda"
    ]
    
    test_df  = spark_session.createDataFrame(test_data, test_columnas)
    test_df1 = renombrar_educacion(test_df)
    columnas = ["nivel_educativo", "estado_fisico", "recuento_viviendas_educacion"]
    assert test_df1.columns == columnas
    assert test_df1.filter("nivel_educativo = 'ENSEÑANZA ESPECIAL'").count() == 1
    assert test_df1.filter("estado_fisico = 'Bueno'").count() == 1
    assert test_df1.filter("recuento_viviendas_educacion = 9").count() == 1


def test_limpiar_educacion(spark_session):
    test_data = [
        ("SJ", "CENTRAL", "", "Bueno", "SECUNDARIA", 10, "False"),
        ("SJ", "CENTRAL", "CATEDRAL", "Bueno", "SECUNDARIA", 5, "False"),  
        ("SJ", "CENTRAL", "CATEDRAL", "Bueno", "", 3, "False"),  
        ("SJ", "CENTRAL", "CATEDRAL", "Bueno", "SECUNDARIA", 8, "True") 
    ]
    columnas = [
        "Provincia", "Canton", "Distrito",
        "estado_fisico", "nivel_educativo",
        "recuento_viviendas_educacion",
        "IsGrandTotalRowTotal"
    ]    
    test_df  = spark_session.createDataFrame(test_data, columnas)
    test_df1 = limpiar_educacion(test_df)
    columnas_finales = [
        "Provincia", "Canton", "Distrito",
        "estado_fisico", "nivel_educativo",
        "recuento_viviendas_educacion"
    ]
    assert test_df1.count() == 1
    assert set(test_df1.columns) == set(columnas_finales)


def test_normalizar_llaves(spark_session):
    test_data = [
        ("san jose", "central", "Catedral" )
    ]
    columnas = ["Provincia", "Canton", "Distrito"]
    test_df  = spark_session.createDataFrame(test_data, columnas)
    test_df1 = normalizar_llaves(test_df)
    assert test_df1.filter("Provincia = 'SAN JOSE'").count() == 1
    assert test_df1.filter("Canton = 'CENTRAL'").count() == 1
    assert test_df1.filter("Distrito = 'CATEDRAL'").count() == 1


def test_get_indice_escolaridad(spark_session):
    test_data = [
        ("SJ", "CENTRAL", "CATEDRAL", "Bueno", "PRIMARIA", 10),
        ("SJ", "CENTRAL", "CATEDRAL", "Bueno", "SECUNDARIA", 20),
        ("SJ", "CENTRAL", "CATEDRAL", "Bueno", "UNIVERSITARIA", 5),
        ("SJ", "CENTRAL", "CATEDRAL", "Bueno", "DESCONOCIDO", 100),
    ]

    columnas = [
        "Provincia",
        "Canton",
        "Distrito",
        "estado_fisico",
        "nivel_educativo",
        "recuento_viviendas_educacion",
    ]

    test_df   = spark_session.createDataFrame(test_data, columnas)
    resultado = get_indice_escolaridad(test_df)
    fila = resultado.collect()[0]
    esperado = (1 * 10 + 2 * 20 + 4 * 5) / (10 + 20 + 5)

    assert resultado.count() == 1
    assert fila["Provincia"] == "SJ"
    assert fila["indice_escolaridad"] == pytest.approx(esperado)


def test_get_pobreza_dominante(spark_session):
    test_data = [
        ("SJ", "CENTRAL", "CATEDRAL", "Bueno", "No Pobre", 10),
        ("SJ", "CENTRAL", "CATEDRAL", "Bueno", "Pobre", 25),
        ("SJ", "CENTRAL", "CATEDRAL", "Bueno", "Por investigar", 100),
    ]

    columnas = [
        "Provincia",
        "Canton",
        "Distrito",
        "estado_fisico",
        "estado_pobreza",
        "recuento_viviendas_Ssocial",
    ]

    test_df   = spark_session.createDataFrame(test_data, columnas)
    resultado = get_pobreza_dominante(test_df)

    assert resultado.count() == 1
    fila = resultado.collect()[0]
    assert fila["Provincia"] == "SJ"
    assert fila["pobreza_dominante"] == "Pobre"


def test_juntar(spark_session):
    test_data_1 = [
        ("SJ", "CENTRAL", "CATEDRAL", "Bueno", 2.5),
        ("SJ", "CENTRAL", "ZAPOTE", "Bueno", None),
    ]

    columnas_1 = [
        "Provincia",
        "Canton",
        "Distrito",
        "estado_fisico",
        "indice_escolaridad",
    ]

    test_data_2 = [
        ("SJ", "CENTRAL", "CATEDRAL", "Bueno", "No Pobre"),
        ("SJ", "CENTRAL", "ZAPOTE", "Bueno", "Pobre"),
    ]

    columnas_2 = [
        "Provincia",
        "Canton",
        "Distrito",
        "estado_fisico",
        "pobreza_dominante",
    ]

    df1 = spark_session.createDataFrame(test_data_1, columnas_1)
    df2 = spark_session.createDataFrame(test_data_2, columnas_2)

    resultado = juntar(df1, df2)

    assert resultado.count() == 1
    fila = resultado.collect()[0]
    assert fila["Provincia"] == "SJ"
    assert fila["Distrito"] == "CATEDRAL"
    assert fila["indice_escolaridad"] == pytest.approx(2.5)
    assert fila["pobreza_dominante"] == "No Pobre"


def test_cargar_datos(spark_session):
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"

    test_data_Ssocial = cargar_DataFrame(
        spark_session,
        str(data_dir / "SS-x-Vivienda_21-8-24_mod.json")
    )

    test_data_educacion = cargar_DataFrame(
        spark_session,
        str(data_dir / "Svivienda-x-educacion_2023.json")
    )

    assert test_data_Ssocial.count() > 0
    assert test_data_educacion.count() > 0


def test_generar_embedding(spark_session):
    test_data = [
        ("prueba prueba prueba prueba prueba prueba prueba prueba prueba",),
        ("prueba2 prueba2 prueba2 prueba2 prueba2 prueba2 prueba2 prueba2 prueba2",)
    ]

    test_columna= ["descripcion"]
    test_df = spark_session.createDataFrame(test_data, test_columna)
    test_df_embedding = (
        test_df
    .withColumn("embedding", generate_embedding(col("descripcion")))
    .withColumn("dim", size(col("embedding")))
)
    assert "embedding" in test_df_embedding.columns
    assert test_df_embedding.filter(col("embedding").isNull()).count() == 0
    dimensiones = [row["dim"] for row in test_df_embedding.select("dim").collect()]
    for d in dimensiones:
        assert d == 768

