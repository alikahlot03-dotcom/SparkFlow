import os
import sys
from pathlib import Path
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.regression import LinearRegression
from pyspark.ml.fpm import FPGrowth
from pyspark.sql.types import ArrayType

os.environ["HADOOP_HOME"] = r"D:\hadoop-3.5.0"
os.environ["PATH"] = os.environ["HADOOP_HOME"] + r"\bin;" + os.environ["PATH"]

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import functions as F
from pyspark.sql.types import NumericType, StringType, IntegralType
from pyspark.sql import SparkSession
from pyspark.ml.feature import StandardScaler

from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    StringIndexer,
    OneHotEncoder,
    VectorAssembler,
    IndexToString,
)
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator


def get_spark_session():
    spark = SparkSession.builder.appName("SparkFlow").master("local[*]").getOrCreate()

    spark.sparkContext.setLogLevel("ERROR")

    return spark


def handle_missing_values(df):
    numeric_fields = []
    string_columns = []

    for field in df.schema.fields:
        if isinstance(field.dataType, NumericType):
            numeric_fields.append((field.name, field.dataType))
        elif isinstance(field.dataType, StringType):
            string_columns.append(field.name)

    expressions = []

    for index, (column, data_type) in enumerate(numeric_fields):
        safe_column = F.col(f"`{column.replace('`', '``')}`")

        expressions.append(
            F.count(F.when(safe_column.isNull(), 1)).alias(f"missing_{index}")
        )

        expressions.append(F.avg(safe_column).alias(f"mean_{index}"))

    if expressions:
        statistics = df.agg(*expressions).first()

        for index, (column, data_type) in enumerate(numeric_fields):
            missing_count = statistics[f"missing_{index}"]
            mean_value = statistics[f"mean_{index}"]

            if missing_count == 0 or mean_value is None:
                continue

            replacement = F.round(F.lit(mean_value), 2)

            if isinstance(data_type, IntegralType):
                replacement = F.round(replacement)

            safe_column = F.col(f"`{column.replace('`', '``')}`")

            df = df.withColumn(
                column,
                F.when(safe_column.isNull(), replacement.cast(data_type)).otherwise(
                    safe_column
                ),
            )

    if string_columns:
        df = df.fillna("Unknown", subset=string_columns)

    return df


def remove_duplicate_records(df):
    before_count = df.count()

    df = df.dropDuplicates()

    after_count = df.count()

    removed_count = before_count - after_count

    return df, removed_count


def train_classification_model(df, label_column, feature_columns):

    if not feature_columns:
        raise ValueError("Please select at least one feature column.")

    if label_column not in df.columns:
        raise ValueError("Target column was not found.")

    if label_column in feature_columns:
        raise ValueError("Target column cannot be used as a feature.")

    for column in feature_columns:
        if column not in df.columns:
            raise ValueError(f"Feature column not found: {column}")

    df = df.dropna(subset=[label_column])

    numeric_features = []
    categorical_features = []

    for column in feature_columns:
        if isinstance(df.schema[column].dataType, NumericType):
            numeric_features.append(column)
        else:
            categorical_features.append(column)

    if not numeric_features and not categorical_features:
        raise ValueError("No valid feature columns found.")

    stages = []

    label_indexer = StringIndexer(
        inputCol=label_column,
        outputCol="label",
        handleInvalid="skip",
    )

    stages.append(label_indexer)

    indexed_columns = []

    for index, column in enumerate(categorical_features):
        indexed_column = f"indexed_{index}"

        stages.append(
            StringIndexer(
                inputCol=column,
                outputCol=indexed_column,
                handleInvalid="keep",
            )
        )

        indexed_columns.append(indexed_column)

    encoded_columns = []

    if indexed_columns:
        encoded_columns = [f"encoded_{index}" for index in range(len(indexed_columns))]

        stages.append(
            OneHotEncoder(
                inputCols=indexed_columns,
                outputCols=encoded_columns,
            )
        )

    stages.append(
        VectorAssembler(
            inputCols=numeric_features + encoded_columns,
            outputCol="features",
            handleInvalid="skip",
        )
    )

    stages.append(
        RandomForestClassifier(
            labelCol="label",
            featuresCol="features",
            numTrees=20,
            seed=42,
        )
    )

    pipeline = Pipeline(stages=stages)

    training_data, testing_data = df.randomSplit(
        [0.8, 0.2],
        seed=42,
    )

    if training_data.isEmpty() or testing_data.isEmpty():
        raise ValueError("Not enough data for training and testing.")

    model = pipeline.fit(training_data)

    predictions = model.transform(testing_data)

    accuracy = MulticlassClassificationEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName="accuracy",
    ).evaluate(predictions)

    f1_score = MulticlassClassificationEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName="f1",
    ).evaluate(predictions)

    return {
        "accuracy": accuracy,
        "f1_score": f1_score,
        "training_rows": training_data.count(),
        "testing_rows": testing_data.count(),
        "predictions": predictions,
    }


def train_and_save_classification_model(
    df,
    label_column,
    feature_columns,
    model_path="models/classification_model",
):
    if not feature_columns:
        raise ValueError("Select at least one feature column.")

    if label_column not in df.columns:
        raise ValueError("Target column was not found.")

    if label_column in feature_columns:
        raise ValueError("Target column cannot be used as a feature.")

    training_df = df.dropna(subset=[label_column])

    label_indexer = StringIndexer(
        inputCol=label_column,
        outputCol="label",
        handleInvalid="skip",
    )

    label_model = label_indexer.fit(training_df)
    training_df = label_model.transform(training_df)

    numeric_features = []
    categorical_features = []

    for column in feature_columns:
        if isinstance(training_df.schema[column].dataType, NumericType):
            numeric_features.append(column)
        else:
            categorical_features.append(column)

    stages = []
    encoded_columns = []

    for index, column in enumerate(categorical_features):
        index_column = f"indexed_{index}"
        encoded_column = f"encoded_{index}"

        stages.append(
            StringIndexer(
                inputCol=column,
                outputCol=index_column,
                handleInvalid="keep",
            )
        )

        stages.append(
            OneHotEncoder(
                inputCol=index_column,
                outputCol=encoded_column,
            )
        )

        encoded_columns.append(encoded_column)

    stages.append(
        VectorAssembler(
            inputCols=numeric_features + encoded_columns,
            outputCol="features",
            handleInvalid="skip",
        )
    )

    stages.append(
        RandomForestClassifier(
            labelCol="label",
            featuresCol="features",
            numTrees=20,
            seed=42,
        )
    )

    stages.append(
        IndexToString(
            inputCol="prediction",
            outputCol="predicted_category",
            labels=label_model.labels,
        )
    )

    pipeline = Pipeline(stages=stages)
    trained_model = pipeline.fit(training_df)

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    trained_model.write().overwrite().save(model_path)

    return {
        "model_path": model_path,
        "training_rows": training_df.count(),
        "classes": label_model.labels,
    }


from pyspark.ml import PipelineModel


def predict_classification(
    df, feature_columns, model_path="models/classification_model"
):

    if not Path(model_path).exists():
        raise ValueError("Trained classification model not found.")

    for column in feature_columns:
        if column not in df.columns:
            raise ValueError(f"Missing feature column: {column}")

    model = PipelineModel.load(model_path)

    predictions = model.transform(df)

    result = predictions.select(
        *df.columns,
        "predicted_category",
    )

    return result

    if not Path(model_path).exists():
        raise ValueError("Trained classification model not found.")

    for column in feature_columns:
        if column not in df.columns:
            raise ValueError(f"Missing feature column: {column}")

    model = PipelineModel.load(model_path)

    predictions = model.transform(df)

    result = predictions.select("*", "predicted_category")

    return result


def run_kmeans_clustering(df, feature_columns, k=3):

    if not feature_columns:
        raise ValueError("Please select at least one feature column.")

    for column in feature_columns:
        if column not in df.columns:
            raise ValueError(f"Feature column not found: {column}")

        if not isinstance(df.schema[column].dataType, NumericType):
            raise ValueError(f"Column must be numeric: {column}")

    if "cluster" in df.columns:
        raise ValueError("The dataset already contains a column named 'cluster'.")

    working_df = df.dropna(subset=feature_columns)

    if working_df.count() < k:
        raise ValueError("Number of valid rows must be greater than or equal to K.")

    assembler = VectorAssembler(
        inputCols=feature_columns,
        outputCol="raw_features",
    )

    scaler = StandardScaler(
        inputCol="raw_features",
        outputCol="scaled_features",
        withStd=True,
        withMean=True,
    )

    kmeans = KMeans(
        featuresCol="scaled_features",
        predictionCol="prediction",
        k=k,
        seed=42,
        maxIter=20,
    )

    pipeline = Pipeline(stages=[assembler, scaler, kmeans])

    model = pipeline.fit(working_df)

    predictions = model.transform(working_df)

    evaluator = ClusteringEvaluator(
        featuresCol="scaled_features",
        predictionCol="prediction",
        metricName="silhouette",
    )

    silhouette = evaluator.evaluate(predictions)

    cluster_counts = {
        row["prediction"]: row["count"]
        for row in predictions.groupBy("prediction").count().collect()
    }

    result_df = predictions.select(
        *working_df.columns,
        F.col("prediction").cast("int").alias("cluster"),
    )

    return {
        "predictions": result_df,
        "silhouette": silhouette,
        "cluster_counts": cluster_counts,
        "processed_rows": working_df.count(),
    }


def run_regression(df, target_column, feature_columns):

    if not feature_columns:
        raise ValueError("Please select at least one feature column.")

    if target_column not in df.columns:
        raise ValueError("Target column not found.")

    if target_column in feature_columns:
        raise ValueError("Target column cannot be used as a feature.")

    if "predicted_value" in df.columns:
        raise ValueError("Dataset already contains predicted_value column.")

    if not isinstance(df.schema[target_column].dataType, NumericType):
        raise ValueError("Target column must be numeric.")

    for column in feature_columns:
        if column not in df.columns:
            raise ValueError(f"Feature column not found: {column}")

        if not isinstance(df.schema[column].dataType, NumericType):
            raise ValueError(f"Feature column must be numeric: {column}")

    working_df = df.dropna(subset=feature_columns + [target_column])

    if working_df.count() < 5:
        raise ValueError("Not enough valid rows for Regression.")

    assembler = VectorAssembler(
        inputCols=feature_columns,
        outputCol="features",
        handleInvalid="skip",
    )

    regression = LinearRegression(
        featuresCol="features",
        labelCol=target_column,
        predictionCol="predicted_value",
        maxIter=20,
    )

    pipeline = Pipeline(stages=[assembler, regression])

    training_data, testing_data = working_df.randomSplit(
        [0.8, 0.2],
        seed=42,
    )

    if training_data.count() < 2 or testing_data.count() < 1:
        raise ValueError("Not enough data for training and testing.")

    model = pipeline.fit(training_data)

    predictions = model.transform(testing_data)

    result_df = predictions.select(
        *working_df.columns,
        "predicted_value",
    )

    return {
        "predictions": result_df,
        "training_rows": training_data.count(),
        "testing_rows": testing_data.count(),
    }


def run_fp_growth(
    df,
    items_column,
    min_support=0.3,
    min_confidence=0.6,
):
    if items_column not in df.columns:
        raise ValueError("Items column not found.")

    if not 0 < min_support <= 1:
        raise ValueError("Min Support must be between 0 and 1.")

    if not 0 <= min_confidence <= 1:
        raise ValueError("Min Confidence must be between 0 and 1.")

    column_type = df.schema[items_column].dataType

    if isinstance(column_type, ArrayType):
        working_df = df.select(items_column)
    else:
        working_df = df.select(
            F.split(F.col(items_column), r"\s*,\s*").alias(items_column)
        )

    working_df = working_df.select(
        F.array_distinct(
            F.filter(F.col(items_column), lambda x: x.isNotNull() & (F.trim(x) != ""))
        ).alias(items_column)
    )

    working_df = working_df.filter(F.size(F.col(items_column)) > 0)

    if working_df.count() == 0:
        raise ValueError("No valid transactions found.")

    fp_growth = FPGrowth(
        itemsCol=items_column,
        minSupport=min_support,
        minConfidence=min_confidence,
    )

    model = fp_growth.fit(working_df)

    itemsets_df = model.freqItemsets.select(
        F.concat_ws(", ", F.col("items")).alias("items"),
        F.col("freq").alias("frequency"),
    )

    rules_df = model.associationRules.select(
        F.concat_ws(", ", F.col("antecedent")).alias("antecedent"),
        F.concat_ws(", ", F.col("consequent")).alias("consequent"),
        F.col("confidence"),
        F.col("lift"),
        F.col("support"),
    )

    return {
        "itemsets": itemsets_df,
        "rules": rules_df,
        "transactions": working_df.count(),
        "itemsets_count": itemsets_df.count(),
        "rules_count": rules_df.count(),
    }
