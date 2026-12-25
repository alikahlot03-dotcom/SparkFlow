import streamlit as stl
from datetime import datetime
from pyspark.sql.types import NumericType

from services.dataset_service import (
    load_dataset,
    get_dataset_info,
    get_dataset_preview,
)

from services.spark_service import (
    handle_missing_values,
    remove_duplicate_records,
    train_and_save_classification_model,
    predict_classification,
    run_kmeans_clustering,
    run_regression,
    run_fp_growth,
)

from services.storage_service import (
    save_processed_file,
    upload_file_to_supabase,
    get_download_url,
)

from services.job_service import save_job, load_jobs

stl.title("Upload Dataset")
stl.write("Upload your dataset to start processing it.")

uploaded_file = stl.file_uploader(
    "Choose a dataset",
    type=["csv", "json", "parquet"],
)

if uploaded_file is not None:

    try:
        df, file_path = load_dataset(uploaded_file)

        stl.success("Dataset uploaded successfully!")

        stl.subheader("Dataset Information")

        info = get_dataset_info(df, file_path)

        col1, col2, col3 = stl.columns(3)
        col4, col5 = stl.columns(2)

        col1.metric("Rows", info["rows"])
        col2.metric("Columns", info["columns"])
        col3.metric("Missing Values", info["missing_values"])
        col4.metric("Duplicate Rows", info["duplicate_rows"])
        col5.metric("File Size", f'{info["file_size"]:.2f} KB')

        stl.subheader("Dataset Preview")

        preview_data = get_dataset_preview(df)
        stl.dataframe(preview_data, use_container_width=True)

        stl.divider()

        stl.subheader("Data Preparation")

        preparation_options = [
            "Handling Missing Values",
            "Removing Duplicate Records",
        ]

        selected_preparations = stl.multiselect(
            "Select preparation operations",
            preparation_options,
        )

        stl.divider()

        stl.subheader("Data Analytics")

        analytics_options = [
            "Classification",
            "Regression",
            "K-Means Clustering",
            "FP-Growth",
        ]

        selected_analytics = stl.multiselect(
            "Select analytics tasks",
            analytics_options,
        )

        classification_mode = None
        classification_label = None
        classification_features = []

        if "Classification" in selected_analytics:

            stl.subheader("Classification Settings")

            classification_mode = stl.radio(
                "Select Classification Mode",
                ["Train Model", "Predict New Data"],
                horizontal=True,
            )

            if classification_mode == "Train Model":

                classification_label = stl.selectbox(
                    "Select Target Column",
                    df.columns,
                )

                feature_columns = [
                    column for column in df.columns if column != classification_label
                ]

                classification_features = stl.multiselect(
                    "Select Feature Columns",
                    feature_columns,
                    default=feature_columns,
                )

        regression_target = None
        regression_features = []

        if "Regression" in selected_analytics:

            stl.subheader("Regression Settings")

            numeric_columns = [
                field.name
                for field in df.schema.fields
                if isinstance(field.dataType, NumericType)
            ]

            if numeric_columns:

                regression_target = stl.selectbox(
                    "Select Target Column",
                    numeric_columns,
                    key="regression_target",
                )

                available_regression_features = [
                    column for column in numeric_columns if column != regression_target
                ]

                regression_features = stl.multiselect(
                    "Select Feature Columns",
                    available_regression_features,
                    default=available_regression_features,
                    key="regression_features",
                )

            else:
                stl.warning("Regression requires at least one numeric column.")

        kmeans_features = []
        kmeans_k = 3

        if "K-Means Clustering" in selected_analytics:

            stl.subheader("K-Means Settings")

            numeric_columns = [
                field.name
                for field in df.schema.fields
                if isinstance(field.dataType, NumericType)
            ]

            kmeans_features = stl.multiselect(
                "Select Numeric Features",
                numeric_columns,
                default=numeric_columns,
                key="kmeans_features",
            )

            kmeans_k = stl.number_input(
                "Number of Clusters (K)",
                min_value=2,
                max_value=10,
                value=3,
                step=1,
            )

        fp_items_column = None
        fp_min_support = 0.3
        fp_min_confidence = 0.6

        if "FP-Growth" in selected_analytics:

            stl.subheader("FP-Growth Settings")

            fp_items_column = stl.selectbox(
                "Select Transactions Column",
                df.columns,
                key="fp_items_column",
            )

            fp_min_support = stl.slider(
                "Minimum Support",
                min_value=0.1,
                max_value=1.0,
                value=0.3,
                step=0.05,
            )

            fp_min_confidence = stl.slider(
                "Minimum Confidence",
                min_value=0.1,
                max_value=1.0,
                value=0.6,
                step=0.05,
            )

        stl.divider()

        if stl.button("Run Job", type="primary"):

            if not selected_preparations and not selected_analytics:

                stl.warning("Please select at least one operation.")

            elif (
                "Classification" in selected_analytics
                and classification_mode == "Train Model"
                and not classification_features
            ):

                stl.warning("Please select feature columns.")

            elif "Regression" in selected_analytics and (
                regression_target is None or not regression_features
            ):

                stl.warning(
                    "Please select a target column and at least one feature column for Regression."
                )

            elif "K-Means Clustering" in selected_analytics and not kmeans_features:

                stl.warning("Please select at least one numeric feature.")

            elif "FP-Growth" in selected_analytics and fp_items_column is None:

                stl.warning("Please select the transactions column.")

            else:

                jobs = load_jobs()

                job_id = (
                    max(
                        [job.get("id", 0) for job in jobs],
                        default=0,
                    )
                    + 1
                )

                results = {}
                analytics_results = {}

                processed_df = df
                prediction_result = None
                clustering_df = None
                regression_df = None
                fp_growth_results = None

                output_path = None
                remote_path = None
                download_url = None

                start_time = datetime.now()

                try:

                    with stl.status(
                        "Starting Spark job...",
                        expanded=True,
                    ) as status:

                        if selected_preparations:

                            status.update(label="Preparing dataset...")
                            stl.write("Preparing dataset...")

                            if "Handling Missing Values" in selected_preparations:

                                before_info = get_dataset_info(
                                    processed_df,
                                    file_path,
                                )

                                processed_df = handle_missing_values(processed_df)

                                results["missing_values"] = before_info[
                                    "missing_values"
                                ]

                            if "Removing Duplicate Records" in selected_preparations:

                                processed_df, removed_count = remove_duplicate_records(
                                    processed_df
                                )

                                results["removed_duplicates"] = removed_count

                            stl.write("Data Preparation completed.")

                            output_format = uploaded_file.name.rsplit(".", 1)[
                                -1
                            ].lower()

                            output_path = save_processed_file(
                                processed_df,
                                output_format,
                            )

                            remote_path = upload_file_to_supabase(output_path)

                            download_url = get_download_url(remote_path)

                        if "Classification" in selected_analytics:

                            if classification_mode == "Train Model":

                                status.update(label="Training Classification model...")

                                stl.write("Training Classification model...")

                                training_result = train_and_save_classification_model(
                                    processed_df,
                                    label_column=classification_label,
                                    feature_columns=classification_features,
                                )

                                analytics_results["classification"] = {
                                    "mode": "Train Model",
                                    "training_rows": training_result["training_rows"],
                                    "classes": training_result["classes"],
                                    "model_path": training_result["model_path"],
                                }

                            else:

                                status.update(label="Predicting new data...")

                                stl.write("Running Classification predictions...")

                                prediction_features = processed_df.columns

                                prediction_result = predict_classification(
                                    processed_df,
                                    feature_columns=prediction_features,
                                )

                                stl.write("Saving prediction results...")

                                output_format = uploaded_file.name.rsplit(".", 1)[
                                    -1
                                ].lower()

                                output_path = save_processed_file(
                                    prediction_result,
                                    output_format,
                                )

                                stl.write("Uploading results to cloud storage...")

                                remote_path = upload_file_to_supabase(output_path)

                                download_url = get_download_url(remote_path)

                                analytics_results["classification"] = {
                                    "mode": "Predict New Data",
                                    "prediction_rows": prediction_result.count(),
                                    "output_path": output_path,
                                }

                        if "Regression" in selected_analytics:

                            status.update(label="Running Regression...")

                            stl.write("Running Regression...")

                            regression_result = run_regression(
                                processed_df,
                                target_column=regression_target,
                                feature_columns=regression_features,
                            )

                            regression_df = regression_result["predictions"]

                            analytics_results["regression"] = {
                                "training_rows": regression_result["training_rows"],
                                "testing_rows": regression_result["testing_rows"],
                            }

                            stl.write("Saving Regression results...")

                            output_format = uploaded_file.name.rsplit(".", 1)[
                                -1
                            ].lower()

                            output_path = save_processed_file(
                                regression_df,
                                output_format,
                            )

                            stl.write("Uploading results to cloud storage...")

                            remote_path = upload_file_to_supabase(output_path)

                            download_url = get_download_url(remote_path)

                        if "K-Means Clustering" in selected_analytics:

                            status.update(label="Running K-Means Clustering...")

                            stl.write("Running K-Means Clustering...")

                            kmeans_result = run_kmeans_clustering(
                                processed_df,
                                feature_columns=kmeans_features,
                                k=int(kmeans_k),
                            )

                            clustering_df = kmeans_result["predictions"]

                            analytics_results["kmeans"] = {
                                "silhouette": float(kmeans_result["silhouette"]),
                                "cluster_counts": {
                                    int(key): int(value)
                                    for key, value in kmeans_result[
                                        "cluster_counts"
                                    ].items()
                                },
                                "processed_rows": kmeans_result["processed_rows"],
                                "k": int(kmeans_k),
                            }

                            stl.write("Saving clustering results...")

                            output_format = uploaded_file.name.rsplit(".", 1)[
                                -1
                            ].lower()

                            output_path = save_processed_file(
                                clustering_df,
                                output_format,
                            )

                            stl.write("Uploading results to cloud storage...")

                            remote_path = upload_file_to_supabase(output_path)

                            download_url = get_download_url(remote_path)

                        if "FP-Growth" in selected_analytics:

                            status.update(label="Running FP-Growth...")

                            stl.write("Running FP-Growth...")

                            fp_growth_results = run_fp_growth(
                                processed_df,
                                items_column=fp_items_column,
                                min_support=fp_min_support,
                                min_confidence=fp_min_confidence,
                            )

                            analytics_results["fp_growth"] = {
                                "transactions": fp_growth_results["transactions"],
                                "itemsets_count": fp_growth_results["itemsets_count"],
                                "rules_count": fp_growth_results["rules_count"],
                            }

                            stl.write("Saving FP-Growth results...")

                            output_format = uploaded_file.name.rsplit(".", 1)[
                                -1
                            ].lower()

                            output_path = save_processed_file(
                                fp_growth_results["itemsets"],
                                output_format,
                            )

                            stl.write("Uploading results to cloud storage...")

                            remote_path = upload_file_to_supabase(output_path)

                            download_url = get_download_url(remote_path)

                        completion_time = datetime.now()

                        status.update(
                            label="Spark job completed!",
                            state="complete",
                            expanded=False,
                        )

                    if selected_preparations:

                        stl.success("Data Preparation completed successfully!")

                        if "missing_values" in results:

                            stl.write(
                                "Missing values handled:",
                                results["missing_values"],
                            )

                        if "removed_duplicates" in results:

                            stl.write(
                                "Duplicate rows removed:",
                                results["removed_duplicates"],
                            )

                        stl.subheader("Processed Dataset Preview")

                        stl.dataframe(
                            get_dataset_preview(processed_df),
                            use_container_width=True,
                        )

                    if "classification" in analytics_results:

                        classification_result = analytics_results["classification"]

                        stl.subheader("Classification Results")

                        if classification_mode == "Train Model":

                            stl.success("Classification model trained successfully!")

                            stl.write(
                                "Training Rows:",
                                classification_result["training_rows"],
                            )

                            stl.write(
                                "Classes:",
                                classification_result["classes"],
                            )

                            stl.write(
                                "Saved Model:",
                                classification_result["model_path"],
                            )

                        else:

                            stl.success("Predictions completed successfully!")

                            stl.write(
                                "Predicted Rows:",
                                classification_result["prediction_rows"],
                            )

                            stl.subheader("Prediction Preview")

                            stl.dataframe(
                                get_dataset_preview(prediction_result),
                                use_container_width=True,
                            )

                    if "regression" in analytics_results:

                        regression_data = analytics_results["regression"]

                        stl.subheader("Regression Results")

                        stl.success("Regression completed successfully!")

                        col1, col2 = stl.columns(2)

                        col1.metric(
                            "Training Rows",
                            regression_data["training_rows"],
                        )

                        col2.metric(
                            "Testing Rows",
                            regression_data["testing_rows"],
                        )

                        stl.subheader("Regression Predictions Preview")

                        stl.dataframe(
                            get_dataset_preview(regression_df),
                            use_container_width=True,
                        )

                    if "kmeans" in analytics_results:

                        kmeans_data = analytics_results["kmeans"]

                        stl.subheader("K-Means Clustering Results")

                        col1, col2 = stl.columns(2)

                        col1.metric(
                            "Number of Clusters",
                            kmeans_data["k"],
                        )

                        col2.metric(
                            "Silhouette Score",
                            f'{kmeans_data["silhouette"]:.4f}',
                        )

                        stl.write(
                            "Processed Rows:",
                            kmeans_data["processed_rows"],
                        )

                        stl.subheader("Cluster Distribution")

                        cluster_distribution = [
                            {
                                "Cluster": f"Cluster {cluster}",
                                "Rows": count,
                            }
                            for cluster, count in sorted(
                                kmeans_data["cluster_counts"].items()
                            )
                        ]

                        stl.dataframe(
                            cluster_distribution,
                            use_container_width=True,
                        )

                        stl.subheader("Clustering Preview")

                        stl.dataframe(
                            get_dataset_preview(clustering_df),
                            use_container_width=True,
                        )

                    if "fp_growth" in analytics_results:

                        fp_data = analytics_results["fp_growth"]

                        stl.subheader("FP-Growth Results")

                        stl.success("FP-Growth completed successfully!")

                        col1, col2, col3 = stl.columns(3)

                        col1.metric(
                            "Transactions",
                            fp_data["transactions"],
                        )

                        col2.metric(
                            "Frequent Itemsets",
                            fp_data["itemsets_count"],
                        )

                        col3.metric(
                            "Association Rules",
                            fp_data["rules_count"],
                        )

                        stl.subheader("Frequent Itemsets")

                        stl.dataframe(
                            fp_growth_results["itemsets"].limit(20).toPandas(),
                            use_container_width=True,
                        )

                        stl.subheader("Association Rules")

                        stl.dataframe(
                            fp_growth_results["rules"].limit(20).toPandas(),
                            use_container_width=True,
                        )

                    if download_url:

                        stl.success("Output file uploaded successfully!")

                        stl.link_button(
                            "Download Results",
                            download_url,
                        )

                    final_rows = processed_df.count()

                    job_status = "Completed"

                    job = {
                        "id": job_id,
                        "dataset": uploaded_file.name,
                        "file_path": file_path,
                        "output_path": output_path,
                        "output_remote_path": remote_path,
                        "output_format": (
                            output_path.rsplit(".", 1)[-1] if output_path else None
                        ),
                        "download_url": download_url,
                        "preparations": selected_preparations.copy(),
                        "analytics": selected_analytics.copy(),
                        "preparation_results": results,
                        "analytics_results": analytics_results,
                        "status": job_status,
                        "created_at": start_time.strftime("%Y-%m-%d %H:%M:%S"),
                        "completed_at": completion_time.strftime("%Y-%m-%d %H:%M:%S"),
                        "execution_seconds": (
                            completion_time - start_time
                        ).total_seconds(),
                        "final_rows": final_rows,
                    }

                    save_job(job)

                    stl.success("Job saved to History successfully!")

                    stl.write("Job Status: Completed")

                    stl.write(
                        "Execution Time:",
                        f"{job['execution_seconds']:.2f} seconds",
                    )

                except Exception as error:

                    stl.error(f"Job execution failed: {error}")

                    failed_job = {
                        "id": job_id,
                        "dataset": uploaded_file.name,
                        "status": "Failed",
                        "error_message": str(error),
                        "created_at": start_time.strftime("%Y-%m-%d %H:%M:%S"),
                    }

                    save_job(failed_job)

    except Exception as error:

        stl.error(f"Error processing dataset: {error}")
