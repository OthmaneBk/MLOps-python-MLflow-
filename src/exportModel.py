import os, shutil, mlflow.sklearn
from mlflow import MlflowClient

# 1. On force l'alias
client = MlflowClient()
client.set_registered_model_alias(name="churn-predictor", alias="production", version="1")

# 2. On nettoie (sans indenter le reste)
if os.path.exists("models/production_model"):
    shutil.rmtree("models/production_model")

# 3. On télécharge et on sauvegarde (bien à l'extérieur du if)
model = mlflow.sklearn.load_model("models:/churn-predictor@production")
mlflow.sklearn.save_model(model, "models/production_model")

print("Modele exporte avec succes dans models/production_model !")