"""Load training and testing data from MySQL."""

import logging
import os

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import OperationalError, SQLAlchemyError

logger = logging.getLogger(__name__)


class DataLoader:
    """Handle database configuration and data extraction."""

    REQUIRED_COLUMNS = (
        "trans_date_trans_time, merchant, category, amt, gender, "
        "city_pop, job, dob, lat, `long`, merch_lat, merch_long, is_fraud"
    )

    def __init__(self):
        load_dotenv()

        try:
            port = int(os.getenv("DB_PORT", "3306"))
        except ValueError as exc:
            raise ValueError("DB_PORT must be an integer.") from exc

        if not 1 <= port <= 65535:
            raise ValueError("DB_PORT must be between 1 and 65535.")

        self.db_config = {
            "drivername": "mysql+pymysql",
            "username": os.getenv("DB_USERNAME", "root"),
            "password": os.getenv("DB_PASSWORD"),
            "host": os.getenv("DB_HOST", "localhost"),
            "port": port,
            "database": os.getenv("DB_NAME", "fraud_detection"),
        }

        for key in ("username", "password", "host", "database"):
            if not self.db_config[key]:
                raise ValueError(f"Missing database setting: {key}. Check your .env file.")

    def _load_table(self, connection, table_name):
        """Read one of the fixed training/testing tables."""
        query = text(f"SELECT {self.REQUIRED_COLUMNS} FROM {table_name}")
        df = pd.read_sql_query(query, con=connection)

        if df.empty:
            raise ValueError(f"Database table '{table_name}' is empty.")

        logger.info("Loaded %s: %s", table_name, df.shape)
        return df

    def load_train_test_data(self):
        """Return training and testing DataFrames."""
        engine = None
        try:
            engine = create_engine(
                URL.create(**self.db_config),
                connect_args={"connect_timeout": 10},
            )
            logger.info("Connecting to MySQL database...")

            with engine.connect() as connection:
                train_df = self._load_table(connection, "train_table")
                test_df = self._load_table(connection, "test_table")

            return train_df, test_df

        except OperationalError as exc:
            raise RuntimeError(
                "MySQL operation failed. Check server availability, credentials and database settings."
            ) from exc
        except SQLAlchemyError as exc:
            raise RuntimeError(
                "Database query failed. Check table names, columns and permissions."
            ) from exc
        finally:
            if engine is not None:
                engine.dispose()
                logger.info("Database engine disposed.")

    def load_train_val_test_data(self, val_size=0.2):
        """Split the training table chronologically; preserve the test table."""
        if not 0 < val_size < 1:
            raise ValueError("val_size must be between 0 and 1 (exclusive).")

        train_df, test_df = self.load_train_test_data()
        time_col = "trans_date_trans_time"

        train_df[time_col] = pd.to_datetime(train_df[time_col], errors="raise")
        test_times = pd.to_datetime(test_df[time_col], errors="raise")

        if train_df[time_col].isna().any() or test_times.isna().any():
            raise ValueError("Missing transaction timestamps.")

        if train_df[time_col].max() >= test_times.min():
            raise ValueError("Training and test periods overlap or are out of order.")

        train_df = train_df.sort_values(time_col).reset_index(drop=True)
        split_idx = int(len(train_df) * (1 - val_size))
        cutoff = train_df[time_col].iloc[split_idx]

        # Keep transactions with identical timestamps in the same subset.
        val_df = train_df[train_df[time_col] >= cutoff].reset_index(drop=True)
        train_df = train_df[train_df[time_col] < cutoff].reset_index(drop=True)

        if train_df.empty or val_df.empty:
            raise ValueError("Not enough distinct timestamps for a chronological split.")

        logger.info("Train: %s | Validation: %s | Test: %s",
                    train_df.shape, val_df.shape, test_df.shape)

        return train_df, val_df, test_df
