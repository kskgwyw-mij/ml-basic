from sklearn.tree import DecisionTreeRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.pipeline import Pipeline


numeric_pipeline = Pipeline(steps=[
    ("num-imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("cat-imputer", SimpleImputer(strategy="constant", fill_value="Leer")),
    ("encoder", OneHotEncoder(sparse_output=False))
])

preprocessor = ColumnTransformer(transformers=[
    (
        "numeric-pipeline",
        numeric_pipeline,
        make_column_selector(dtype_include=["int64", "float64"])
    ),(
        "categorical-pipeline",
        categorical_pipeline,
        make_column_selector(dtype_exclude=["int64", "float64"])
    )
])

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("estimator", DecisionTreeRegressor())
])