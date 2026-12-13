"""
Feature Engineering Module
Creates 20 input features from cleaned transaction data.
"""

import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Handles feature engineering for fraud detection."""

    @staticmethod
    def haversine_distance(lat1, lon1, lat2, lon2):
        """Calculate geographical distance in kilometers."""

        R = 6371.0  # Earth radius in km

        lat1_rad = np.radians(np.asarray(lat1, dtype=np.float64))
        lon1_rad = np.radians(np.asarray(lon1, dtype=np.float64))
        lat2_rad = np.radians(np.asarray(lat2, dtype=np.float64))
        lon2_rad = np.radians(np.asarray(lon2, dtype=np.float64))

        dlat = lat2_rad - lat1_rad
        dlon = lon2_rad - lon1_rad

        a = (np.sin(dlat / 2) ** 2 + np.cos(lat1_rad)
             * np.cos(lat2_rad) * np.sin(dlon / 2) ** 2)

        a = np.clip(a, 0.0, 1.0)
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

        return R * c

    def engineer_features(self, df):
        """Generate features from a cleaned DataFrame."""

        logger.info("Engineering features...")

        # 1. Validate input
        required = [
            'trans_date_trans_time', 'merchant', 'category', 'amt',
            'gender', 'city_pop', 'job', 'dob', 'lat', 'long',
            'merch_lat', 'merch_long'
        ]

        if not isinstance(df, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame.")

        if df.empty or not df.columns.is_unique:
            raise ValueError("Empty dataset or duplicate column names.")

        missing = [col for col in required if col not in df]

        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        df_featured = df[required].copy()

        if df_featured.isna().any().any():
            raise ValueError("Input contains missing values. Run data cleaning.")

        # 2. Time-based features
        time = df_featured['trans_date_trans_time'].dt

        df_featured['hour'] = time.hour.astype('int8')
        df_featured['day_of_week'] = time.dayofweek.astype('int8')

        hour = df_featured['hour']
        day = df_featured['day_of_week']

        df_featured['is_night'] = (
            (hour <= 4) | (hour >= 22)
        ).astype('int8')

        df_featured['is_weekend'] = (day >= 5).astype('int8')

        # Cyclical time features
        df_featured['hour_sin'] = np.sin(
            2 * np.pi * hour / 24
        ).astype('float32')

        df_featured['hour_cos'] = np.cos(
            2 * np.pi * hour / 24
        ).astype('float32')

        df_featured['day_sin'] = np.sin(
            2 * np.pi * day / 7
        ).astype('float32')

        df_featured['day_cos'] = np.cos(
            2 * np.pi * day / 7
        ).astype('float32')

        # 3. Age and age group features
        dob = df_featured['dob'].dt

        before_birthday = (
            (time.month < dob.month) |
            ((time.month == dob.month) & (time.day < dob.day))
        )

        age = time.year - dob.year - before_birthday.astype('int8')

        if (age < 0).any():
            raise ValueError("Invalid customer age.")

        df_featured['age'] = age.astype('int16')

        df_featured['age_group'] = pd.cut(
            age,
            bins=[-1, 17, 29, 44, 59, np.inf],
            labels=['0-17', '18-29', '30-44', '45-59', '60+'],
            ordered=False
        )

        # 4. Geographical distance
        df_featured['dist_to_merchant'] = self.haversine_distance(
            df_featured['lat'], df_featured['long'],
            df_featured['merch_lat'], df_featured['merch_long']
        ).astype('float32')

        # 5. Log-transformed features
        if (df_featured[['amt', 'city_pop']] < 0).any().any():
            raise ValueError("Amount and population must be non-negative.")

        df_featured['log_amt'] = np.log1p(
            df_featured['amt']
        ).astype('float32')

        df_featured['log_city_pop'] = np.log1p(
            df_featured['city_pop']
        ).astype('float32')

        df_featured['log_distance'] = np.log1p(
            df_featured['dist_to_merchant']
        )

        # 6. Drop original columns used to create features
        cols_to_drop = [
            'trans_date_trans_time', 'dob', 'lat',
            'long', 'merch_lat', 'merch_long'
        ]

        df_featured = df_featured.drop(columns=cols_to_drop)

        # 7. Validate engineered features
        numeric = df_featured.select_dtypes(include='number')

        if (df_featured.isna().any().any()
                or not np.isfinite(numeric).all().all()):
            raise ValueError(
                "Engineered features contain missing or infinite values."
            )

        # Preserve target when available
        if 'is_fraud' in df.columns:
            df_featured['is_fraud'] = df['is_fraud']

        logger.info(
            "Feature engineering completed. Final shape: %s",
            df_featured.shape
        )

        return df_featured
