import findspark
findspark.init()
from pyspark.sql import SparkSession

from pyspark.ml.feature import VectorAssembler, StandardScaler, OneHotEncoder
from pyspark.ml.functions import vector_to_array
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.feature import StringIndexer
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.ml import Pipeline
from pyspark.sql.functions import trim, col
from pyspark.sql.types import IntegerType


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
    
    # Leemos los datos de la tabla "Proyecto"
    datos = spark.read \
        .format("jdbc") \
        .option("url", "jdbc:postgresql://postgres:5432/sparkdb") \
        .option("dbtable", "Proyecto") \
        .option("user", "sparkuser") \
        .option("password", "sparkpassword") \
        .load()
    
    # Separemos las columnas por tipo categorico y numerico
    categorical_features = ["Provincia", "Canton", "Distrito", "estado_fisico"]
    
    for c in categorical_features:
        datos = datos.withColumn(c, trim(col(c)))
    
    # llenar nulos
    datos = datos.fillna("DESCONOCIDO", subset=categorical_features)
    
    print(f"{len(categorical_features)} categóricas")
    
    indexers = [
        StringIndexer(inputCol=col, outputCol=f"{col}_idx", handleInvalid="keep")
        for col in categorical_features
    ]
    
    label_indexer = StringIndexer(
        inputCol="pobreza_dominante",
        outputCol="label",
        handleInvalid="keep" 
    )
    
    # Separamos los datos para entrenar y validar
    train_df, val_df = datos.randomSplit([0.8, 0.2], seed=27)
    print(f"Entrenamiento: {train_df.count()} | Validación final: {val_df.count()}")
    
    encoder = OneHotEncoder(
        inputCols=[f"{col}_idx" for col in categorical_features],
        outputCols=[f"{col}_vec" for col in categorical_features],
        handleInvalid="keep"
    )
    
    numeric_features = ["indice_escolaridad"]
    
    assembler = VectorAssembler(
        inputCols=[f"{col}_vec" for col in categorical_features] + numeric_features,
        outputCol="features"
    )
    
    evaluator = MulticlassClassificationEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName="accuracy"
    )
    
    # Modelos
    
    lr = LogisticRegression(
        featuresCol="features",
        labelCol="label"
    )
    
    pipeline_lr = Pipeline(stages=
        [label_indexer] +indexers +[encoder, assembler, lr])
    
    grid_lr = (ParamGridBuilder()
               .addGrid(lr.regParam, [0.01, 0.1])
               .addGrid(lr.elasticNetParam, [0.0, 0.5])
               .build())
    
    cv_lr = CrossValidator(estimator=pipeline_lr,
                           estimatorParamMaps=grid_lr,
                           evaluator=evaluator,
                           numFolds=5,
                           seed=27)
    
    model_lr = cv_lr.fit(train_df)
    
    print("Accuracy por combinación:", [f"{m:.4f}" for m in model_lr.avgMetrics])
    
    train_lr = evaluator.evaluate(model_lr.transform(train_df))
    print(f"Accuracy en entrenamiento (Regresión Logística): {train_lr:.4f}")
    
    
    # Entrenamiento del modelo 2, Random Forest
    rf = RandomForestClassifier(featuresCol="features", labelCol="label", seed=27)
    pipeline_rf= Pipeline(stages=
        [label_indexer] +indexers +[encoder, assembler, rf])
    
    grid_rf = (ParamGridBuilder()
               .addGrid(rf.numTrees, [50, 100])
               .addGrid(rf.maxDepth, [5, 10])
               .build())
    
    cv_rf = CrossValidator(estimator=pipeline_rf,
                           estimatorParamMaps=grid_rf,
                           evaluator=evaluator,
                           numFolds=5,
                           seed=27)
    
    model_rf = cv_rf.fit(train_df)
    
    print("Accuracy por combinación (CV):", [f"{m:.4f}" for m in model_rf.avgMetrics])
    
    train_rf = evaluator.evaluate(model_rf.transform(train_df))
    print(f"Accuracy en entrenamiento: {train_rf:.4f}")
    
    
    
    
    # Evaluamos usando val_df
    pred_lr = model_lr.transform(val_df)
    
    # modelo1 = mismas columnas que tarea3 + prediccion
    modelo1 = pred_lr.withColumn("prediccion", col("prediction").cast(IntegerType())) \
                     .select(*datos.columns, "prediccion")
    
    ev_lr = evaluator.evaluate(pred_lr)
    print(f"Validacion: {ev_lr:.4f}\n")
    columnas_base = val_df.columns 
    modelo1 = modelo1.select(*columnas_base, "prediccion")
    
    # Guardamos el modelo 1
    modelo1.write \
        .format("jdbc") \
        .option("url", "jdbc:postgresql://postgres:5432/sparkdb") \
        .option("dbtable", "modelo1") \
        .option("user", "sparkuser") \
        .option("password", "sparkpassword") \
        .mode("overwrite") \
        .save()
    
    modelo1.printSchema()
    
    
    # Evaluamos usando val_df
    pred_rf = model_rf.transform(val_df)
    
    # modelo2 = mismas columnas que tarea3 + prediccion
    modelo2 = pred_rf.withColumn("prediccion", col("prediction").cast(IntegerType())) \
                     .select(*datos.columns, "prediccion")
    
    ev_rf = evaluator.evaluate(pred_rf)
    print(f"AUC (Validacion): {ev_rf:.4f}\n")
    
    # Guardamos el modelo 2
    modelo2.write \
        .format("jdbc") \
        .option("url", "jdbc:postgresql://postgres:5432/sparkdb") \
        .option("dbtable", "modelo2") \
        .option("user", "sparkuser") \
        .option("password", "sparkpassword") \
        .mode("overwrite") \
        .save()
    
    modelo2.printSchema()
    
    
    
    # Leemos los datos de la db.
    for m in ["modelo1", "modelo2"]:
        print(f"--- {m} ---")
        m_data = spark.read \
            .format("jdbc") \
            .option("url", "jdbc:postgresql://postgres:5432/sparkdb") \
            .option("dbtable", m) \
            .option("user", "sparkuser") \
            .option("password", "sparkpassword") \
            .load()
        print("Columnas:", m_data.columns)
        m_data.select("Provincia", "Canton", "Distrito", "pobreza_dominante", "prediccion").show(5)
        best_model = model_lr.bestModel
    datos.groupBy("pobreza_dominante").count().orderBy("count", ascending=False).show()
    print("0=No Pobre, 1=Pobreza Básica, 2=Pobreza Extrema, 3=Vulnerable")


if __name__ == "__main__":
    main()

