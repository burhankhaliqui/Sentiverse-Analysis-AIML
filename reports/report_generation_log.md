# Report Generation Log

Generated on: 2026-05-20

## Files Read

- datasets\final_dataset.csv: read
- datasets\final_labeled_dataset.csv: missing
- datasets\final_sota_clean_dataset.csv: read
- datasets\features\features.csv: missing
- datasets\features\labeled_features.csv: missing
- datasets\features\sota_clean_features.csv: read
- datasets\metadata\dataset_summary.json: read
- datasets\metadata\feature_summary.json: read
- datasets\metadata\model_metrics.json: read
- reports\model_training_report.md: read
- reports\neural_network_report.md: read
- reports\transformer_training_report.md: read
- reports\final_testing_report.md: read
- reports\sota_clean_training_report.md: read

## Figures Inserted

- System architecture diagram: visuals\report_generated\system_architecture.png
- Dataset distribution: visuals\dataset_analysis\dataset_distribution.png
- Sentiment distribution: visuals\dataset_analysis\sentiment_distribution.png
- Emotion distribution: visuals\dataset_analysis\emotion_distribution.png
- Language distribution: visuals\dataset_analysis\language_distribution.png
- Code-switching analysis: visuals\dataset_analysis\code_switching_analysis.png
- Confidence distribution: visuals\model_analysis\confidence_distribution.png
- Logistic Regression confusion matrix: visuals\model_analysis\logistic_regression_hybrid_confusion_matrix.png
- SOTA/model comparison: visuals\report_generated\model_comparison.png

## Tables Created

- Source dataset inventory
- Sentiment distribution
- Emotion distribution
- Language distribution
- Script distribution
- Source distribution
- Train/validation/test split
- Feature group table
- Model comparison table

## Missing Data / Honest Notes

- datasets/final_labeled_dataset.csv is not present after cleanup; labeled counts were read from datasets/metadata/labeled_dataset_counts.json.
- datasets/features/features.csv is not present after cleanup; current feature summary uses datasets/features/sota_clean_features.csv.
- datasets/features/labeled_features.csv is not present after cleanup; SOTA clean features are available.
- datasets/splits/train.csv is not present after cleanup; SOTA split files are used instead.
- datasets/splits/validation.csv is not present after cleanup; SOTA split files are used instead.
- datasets/splits/test.csv is not present after cleanup; SOTA split files are used instead.
## Render / Visual QA

- Render attempt failed because LibreOffice/soffice is not available on this machine (`FileNotFoundError: [WinError 2]`).
- Structural DOCX QA was completed with python-docx instead.
- Visual PNG QA could not be completed in the current environment because LibreOffice is missing.
