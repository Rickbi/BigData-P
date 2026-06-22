import sys
import os
import pytest
from pyspark.sql import SparkSession

@pytest.fixture(scope="session")
def spark_session():
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    spark = (
        SparkSession.builder
        .master("local[1]")
        .appName("test")
        .config("spark.sql.warehouse.dir", "C:/tmp/spark-warehouse")
        .config("spark.driver.host", "localhost")
        .getOrCreate()
    )
    return spark
