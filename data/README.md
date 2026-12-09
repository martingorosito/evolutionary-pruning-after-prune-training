# Datasets

The six benchmark datasets used in the report, as they were used: a header row was added to each file, and the
original values were otherwise left unchanged. The scripts read them from this folder.

| File | Dataset | Source | Licence |
|:--|:--|:--|:--|
| `iris.data` | Iris | [UCI ML Repository](https://archive.ics.uci.edu/dataset/53/iris) | CC BY 4.0 |
| `wine.data` | Wine | [UCI ML Repository](https://archive.ics.uci.edu/dataset/109/wine) | CC BY 4.0 |
| `breast-cancer-wisconsin.data` | Breast Cancer Wisconsin (Original) | [UCI ML Repository](https://archive.ics.uci.edu/dataset/15/breast+cancer+wisconsin+original) | CC BY 4.0 |
| `ionosphere.data` | Ionosphere | [UCI ML Repository](https://archive.ics.uci.edu/dataset/52/ionosphere) | CC BY 4.0 |
| `sonar.all-data` | Connectionist Bench (Sonar, Mines vs. Rocks) | [UCI ML Repository](https://archive.ics.uci.edu/dataset/151/connectionist+bench+sonar+mines+vs+rocks) | CC BY 4.0 |
| `diabetes.csv` | Pima Indians Diabetes | [Kaggle (UCI ML)](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) | CC0 |

Preprocessing is done in each script's `Choose_dataset()`: classes are one-hot encoded and every numeric column is
min-max scaled to [0, 1]. In the Breast dataset the 16 missing `Bare_nuclei` values (`?`) are set to 0. In the
Diabetes dataset, zeros that stand for missing values are kept as they are.

Dua, D. & Graff, C. (2019). *UCI Machine Learning Repository*. University of California, Irvine.
