
import os
import sys

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    AdaBoostRegressor
)

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor

from src.exception import CustomException
from src.logger import logging

from src.utils import (
    save_object,
    load_object,
    evaluate_models
)


class ModelTrainerConfig:

    def __init__(self):
        self.trained_model_file_path = os.path.join(
            'artifacts', 'model.pkl'
        )


class ModelTrainer:

    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(
        self, train_array, test_array, preprocessor_path
    ):

        try:
            logging.info("Splitting training and testing input data")

            X_train, y_train = (
                train_array[:, :-1],
                train_array[:, -1]
            )

            X_test, y_test = (
                test_array[:, :-1],
                test_array[:, -1]
            )

            logging.info("Loading preprocessing object")

            preprocessor = load_object(preprocessor_path)

            models = {
                "Linear Regression": LinearRegression(),
                "Decision Tree": DecisionTreeRegressor(),
                "Random Forest": RandomForestRegressor(),
                "Gradient Boosting": GradientBoostingRegressor(),
                "AdaBoost": AdaBoostRegressor(),
                "K-Neighbors": KNeighborsRegressor()
            }

            logging.info("Evaluating different regression models")

            model_report = evaluate_models(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                models=models
            )

            # Finding the best model
            best_model_name = max(
                model_report,
                key=model_report.get
            )

            best_model_score = model_report[best_model_name]

            best_model = models[best_model_name]

            logging.info(
                f"Best model: {best_model_name}"
            )

            logging.info(
                f"Best model R2 score: {best_model_score}"
            )

            # Saving model and preprocessor together
            model_bundle = {
                "model": best_model,
                "preprocessor": preprocessor
            }

            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=model_bundle
            )

            logging.info("Model training completed successfully")

            return best_model_score

        except Exception as e:
            raise CustomException(e, sys)
