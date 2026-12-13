"""
Data Cleaning Module
Validates and cleans transaction data before feature engineering.
"""

import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class DataCleaner:
    """Apply consistent data quality rules to every dataset."""

    REQUIRED_COLUMNS = [
        'trans_date_trans_time', 'merchant', 'category', 'amt',
        'gender', 'city_pop', 'job', 'dob', 'lat', 'long',
        'merch_lat', 'merch_long', 'is_fraud'
    ]

    CAT_COLS = ['merchant', 'category', 'gender', 'job']

    COORD_LIMITS = {
        'lat': 90, 'long': 180,
        'merch_lat': 90, 'merch_long': 180
    }

    def clean_data(self, df):
        """Return a validated and cleaned DataFrame."""

        # 1. Validate input
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame.")

        if df.empty:
            raise ValueError("Input dataset is empty.")

        if not df.columns.is_unique:
            raise ValueError("Duplicate column names found.")

        missing = [
            col for col in self.REQUIRED_COLUMNS if col not in df
        ]

        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        logger.info("Cleaning data: %s", df.shape)

        clean = df[self.REQUIRED_COLUMNS].copy()
        errors = {}

        # Helper function to record invalid values
        def check(name, invalid):
            count = int(invalid.sum())
            if count:
                errors[name] = count

        # 2. Validate datetime columns
        for col in ['trans_date_trans_time', 'dob']:

            if pd.api.types.is_numeric_dtype(clean[col]):
                raise ValueError(f"{col} must contain dates, not numbers.")

            clean[col] = pd.to_datetime(
                clean[col], errors='coerce'
            )

            if (not pd.api.types.is_datetime64_any_dtype(clean[col])
                    or clean[col].dt.tz is not None):
                raise ValueError(f"{col} must contain timezone-naive dates.")

            check(col, clean[col].isna())

        check(
            'dob_after_transaction',
            clean['dob'] > clean['trans_date_trans_time']
        )

        # 3. Validate categorical columns
        for col in self.CAT_COLS:
            clean[col] = clean[col].astype('string').str.strip()

            check(
                col,
                clean[col].isna() |
                clean[col].eq('').fillna(False)
            )

        # 4. Validate numeric columns
        numeric_cols = [
            'amt', 'city_pop', 'is_fraud', *self.COORD_LIMITS
        ]

        for col in numeric_cols:
            clean[col] = pd.to_numeric(clean[col], errors='coerce')

            check(
                col,
                clean[col].isna() | ~np.isfinite(clean[col])
            )

        # Validate transaction amount
        check('negative_amount', clean['amt'] < 0)

        # Validate population
        pop = clean['city_pop'].where(
            np.isfinite(clean['city_pop'])
        )

        check(
            'invalid_population',
            (pop < 0) | (pop.notna() & (pop % 1 != 0))
        )

        # Validate target variable
        check(
            'invalid_target',
            ~clean['is_fraud'].isin([0, 1])
        )

        # Validate geographical coordinates
        for col, limit in self.COORD_LIMITS.items():
            check(
                f'{col}_out_of_range',
                clean[col].abs() > limit
            )

        # 5. Report data validation errors
        if errors:
            raise ValueError(
                f"Data validation failed (counts by rule): {errors}"
            )

        # 6. Detect duplicate records
        duplicates = int(clean.duplicated().sum())

        if duplicates:
            logger.warning(
                "%d duplicate selected records found; retained.",
                duplicates
            )

        # 7. Optimize datatypes
        for col in self.CAT_COLS:
            clean[col] = clean[col].astype('category')

        clean['is_fraud'] = clean['is_fraud'].astype('int8')

        clean['city_pop'] = pd.to_numeric(
            clean['city_pop'], downcast='integer'
        )

        clean['amt'] = clean['amt'].astype('float64')

        for col in self.COORD_LIMITS:
            clean[col] = clean[col].astype('float32')

        logger.info("Data cleaning completed: %s", clean.shape)

        return clean
