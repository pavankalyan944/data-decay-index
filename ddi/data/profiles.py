"""
profiles.py

Defines the six synthetic business datasets ("profiles") used in the project.

Each profile is a plain Python dictionary that describes:
  - the business setting and what the target column means
  - every feature: its meaning, unit, normal average (mean), normal spread (std)
    and the lowest/highest values that are physically possible (min/max)
  - the TRUE rule that turns features into the target ("feature_weights")
  - which features move in the harmful drift scenarios S2/S3 ("drifting_features")
  - which features move in the harmless seasonal scenario S6 ("seasonal_features")
  - the NEW rule that applies after concept drift ("concept_drift_feature_weights")

How the true rule works (same for every profile):
  1. Every feature is standardised: z = (value - mean) / std
     So z = 0 means "a normal value", z = 2 means "two spreads above normal".
  2. signal = base_value + sum(weight * z) for every feature
  3. One feature also has a curved (quadratic) effect:
         signal = signal + quadratic_weight * (z * z - 1)
     The curve matters: when this feature drifts far outside its normal range,
     its true effect bends in a way the model never saw during training,
     so the model guesses wrongly and performance really drops.
  4. Classification: probability = 1 / (1 + exp(-signal)), target is 0 or 1.
     Regression:     target = signal + random noise (noise_std).

For classification the weights are in "log-odds per one std".
For regression the weights are in "target units per one std".
"""


CREDIT_DEFAULT_PROFILE = {
    "profile_name": "credit_default",
    "task_type": "classification",
    "business_description": "A bank predicts which loan customers will default within 12 months.",
    "target_description": "1 = customer defaulted on the loan, 0 = customer repaid normally",
    "features": [
        {"name": "annual_income", "description": "Customer yearly income", "unit": "EUR",
         "mean": 55000, "std": 18000, "min": 8000, "max": 250000, "is_integer": False},
        {"name": "loan_amount", "description": "Size of the loan", "unit": "EUR",
         "mean": 15000, "std": 8000, "min": 500, "max": 100000, "is_integer": False},
        {"name": "credit_score", "description": "Credit bureau score", "unit": "points",
         "mean": 650, "std": 70, "min": 300, "max": 850, "is_integer": True},
        {"name": "debt_to_income_ratio", "description": "Monthly debt payments divided by monthly income",
         "unit": "ratio", "mean": 0.32, "std": 0.12, "min": 0.0, "max": 1.5, "is_integer": False},
        {"name": "years_employed", "description": "Years with current employer", "unit": "years",
         "mean": 6, "std": 4, "min": 0, "max": 45, "is_integer": False},
        {"name": "number_of_late_payments", "description": "Late payments in the last 2 years",
         "unit": "count", "mean": 1.5, "std": 1.5, "min": 0, "max": 20, "is_integer": True},
    ],
    "base_value": -1.6,
    "feature_weights": {
        "annual_income": -0.5,
        "loan_amount": 0.4,
        "credit_score": -1.2,
        "debt_to_income_ratio": 1.0,
        "years_employed": -0.3,
        "number_of_late_payments": 0.9,
    },
    # Curved effect: risk rises with debt up to a point, then falls again for
    # customers with extreme debt ratios (they are usually backed by guarantors).
    # The model never sees that falling part during training.
    "quadratic_feature": "debt_to_income_ratio",
    "quadratic_weight": -0.5,
    "noise_std": 0.0,
    # Harmful drift (S2, S3): +1 means the feature moves up, -1 means down
    "drifting_features": {"debt_to_income_ratio": 1, "credit_score": -1},
    # Harmless seasonal movement (S6): chosen so their effects on risk cancel out
    "seasonal_features": {"annual_income": 1, "loan_amount": 1},
    # After concept drift: late payments and job stability dominate,
    # the credit score and debt ratio lose their meaning.
    "concept_drift_feature_weights": {
        "annual_income": 0.3,
        "loan_amount": -0.2,
        "credit_score": 0.3,
        "debt_to_income_ratio": 0.0,
        "years_employed": -1.2,
        "number_of_late_payments": 1.8,
    },
}


CUSTOMER_CHURN_PROFILE = {
    "profile_name": "customer_churn",
    "task_type": "classification",
    "business_description": "A subscription company predicts which customers will cancel next month.",
    "target_description": "1 = customer cancelled the subscription, 0 = customer stayed",
    "features": [
        {"name": "monthly_charges", "description": "Amount billed per month", "unit": "EUR",
         "mean": 70, "std": 25, "min": 15, "max": 250, "is_integer": False},
        {"name": "tenure_months", "description": "How long the customer has been subscribed",
         "unit": "months", "mean": 30, "std": 18, "min": 0, "max": 120, "is_integer": True},
        {"name": "support_tickets", "description": "Support requests in the last 3 months",
         "unit": "count", "mean": 2, "std": 1.5, "min": 0, "max": 30, "is_integer": True},
        {"name": "monthly_usage_hours", "description": "Hours the product was used last month",
         "unit": "hours", "mean": 40, "std": 15, "min": 0, "max": 200, "is_integer": False},
        {"name": "discount_percent", "description": "Discount currently applied", "unit": "percent",
         "mean": 10, "std": 6, "min": 0, "max": 60, "is_integer": False},
        {"name": "contract_months_remaining", "description": "Months left on the current contract",
         "unit": "months", "mean": 8, "std": 5, "min": 0, "max": 36, "is_integer": True},
    ],
    "base_value": -1.4,
    "feature_weights": {
        "monthly_charges": 0.6,
        "tenure_months": -1.0,
        "support_tickets": 0.9,
        "monthly_usage_hours": -0.7,
        "discount_percent": -0.3,
        "contract_months_remaining": -0.8,
    },
    # Curved effect: churn rises with price up to a point, but premium-price
    # customers (far above normal) are locked into enterprise deals and rarely leave.
    "quadratic_feature": "monthly_charges",
    "quadratic_weight": -0.4,
    "noise_std": 0.0,
    "drifting_features": {"monthly_charges": 1, "support_tickets": 1},
    "seasonal_features": {"monthly_usage_hours": -1, "support_tickets": -1},
    # After concept drift: product usage becomes the main reason to stay,
    # loyalty and support experience stop mattering.
    "concept_drift_feature_weights": {
        "monthly_charges": -0.4,
        "tenure_months": 0.5,
        "support_tickets": 0.0,
        "monthly_usage_hours": -1.8,
        "discount_percent": -1.0,
        "contract_months_remaining": -0.2,
    },
}


PREDICTIVE_MAINTENANCE_PROFILE = {
    "profile_name": "predictive_maintenance",
    "task_type": "classification",
    "business_description": "A factory predicts which machines will fail in the next shift.",
    "target_description": "1 = machine failed, 0 = machine kept running",
    "features": [
        {"name": "air_temperature_c", "description": "Factory air temperature", "unit": "degrees C",
         "mean": 25, "std": 4, "min": -10, "max": 60, "is_integer": False},
        {"name": "machine_temperature_c", "description": "Machine core temperature",
         "unit": "degrees C", "mean": 70, "std": 8, "min": 20, "max": 150, "is_integer": False},
        {"name": "rotational_speed_rpm", "description": "Spindle rotation speed", "unit": "rpm",
         "mean": 1500, "std": 180, "min": 500, "max": 3500, "is_integer": True},
        {"name": "torque_nm", "description": "Torque on the spindle", "unit": "Nm",
         "mean": 40, "std": 10, "min": 0, "max": 120, "is_integer": False},
        {"name": "tool_wear_minutes", "description": "Minutes the current tool has been used",
         "unit": "minutes", "mean": 110, "std": 60, "min": 0, "max": 400, "is_integer": True},
        {"name": "vibration_mm_s", "description": "Vibration speed measured on the housing",
         "unit": "mm/s", "mean": 3, "std": 1, "min": 0, "max": 20, "is_integer": False},
    ],
    "base_value": -2.0,
    "feature_weights": {
        "air_temperature_c": 0.2,
        "machine_temperature_c": 0.7,
        "rotational_speed_rpm": -0.4,
        "torque_nm": 0.8,
        "tool_wear_minutes": 1.1,
        "vibration_mm_s": 0.9,
    },
    # Curved effect: failure risk rises with temperature up to a point, but very hot
    # machines trigger an automatic slow-down mode that protects them.
    "quadratic_feature": "machine_temperature_c",
    "quadratic_weight": -0.4,
    "noise_std": 0.0,
    "drifting_features": {"machine_temperature_c": 1, "vibration_mm_s": 1},
    "seasonal_features": {"air_temperature_c": 1, "rotational_speed_rpm": 1},
    # After concept drift (e.g. new machine model): speed becomes the main risk,
    # temperature and tool wear stop mattering.
    "concept_drift_feature_weights": {
        "air_temperature_c": 0.2,
        "machine_temperature_c": -0.3,
        "rotational_speed_rpm": 1.6,
        "torque_nm": 0.0,
        "tool_wear_minutes": -0.4,
        "vibration_mm_s": 0.4,
    },
}


ENERGY_CONSUMPTION_PROFILE = {
    "profile_name": "energy_consumption",
    "task_type": "regression",
    "business_description": "An energy provider predicts daily electricity use of office buildings.",
    "target_description": "Daily electricity consumption of the building in kWh",
    "features": [
        {"name": "outdoor_temperature_c", "description": "Average outdoor temperature of the day",
         "unit": "degrees C", "mean": 18, "std": 7, "min": -20, "max": 50, "is_integer": False},
        {"name": "building_size_m2", "description": "Floor area of the building", "unit": "m2",
         "mean": 1200, "std": 400, "min": 100, "max": 6000, "is_integer": False},
        {"name": "occupancy_count", "description": "People in the building that day", "unit": "people",
         "mean": 80, "std": 30, "min": 0, "max": 500, "is_integer": True},
        {"name": "operating_hours", "description": "Hours the building was open", "unit": "hours",
         "mean": 10, "std": 3, "min": 0, "max": 24, "is_integer": False},
        {"name": "insulation_rating", "description": "Insulation quality (1 = poor, 5 = excellent)",
         "unit": "rating", "mean": 3, "std": 1, "min": 1, "max": 5, "is_integer": False},
        {"name": "equipment_age_years", "description": "Average age of heating/cooling equipment",
         "unit": "years", "mean": 8, "std": 4, "min": 0, "max": 40, "is_integer": False},
    ],
    "base_value": 500,
    "feature_weights": {
        "outdoor_temperature_c": 20,
        "building_size_m2": 120,
        "occupancy_count": 60,
        "operating_hours": 80,
        "insulation_rating": -50,
        "equipment_age_years": 40,
    },
    # U-shape: very cold AND very hot days both need more energy
    "quadratic_feature": "outdoor_temperature_c",
    "quadratic_weight": 70,
    "noise_std": 40,
    "drifting_features": {"outdoor_temperature_c": 1, "occupancy_count": 1},
    "seasonal_features": {"occupancy_count": 1, "operating_hours": 1},
    # After concept drift (e.g. energy-saving retrofit): insulation matters far more,
    # building size matters less.
    "concept_drift_feature_weights": {
        "outdoor_temperature_c": 20,
        "building_size_m2": 40,
        "occupancy_count": 60,
        "operating_hours": 30,
        "insulation_rating": -150,
        "equipment_age_years": 110,
    },
}


HOUSING_VALUE_PROFILE = {
    "profile_name": "housing_value",
    "task_type": "regression",
    "business_description": "A property platform estimates the market value of apartments.",
    "target_description": "Market value of the apartment in thousand EUR",
    "features": [
        {"name": "floor_area_m2", "description": "Living area", "unit": "m2",
         "mean": 110, "std": 35, "min": 20, "max": 500, "is_integer": False},
        {"name": "distance_to_city_km", "description": "Distance to the city centre", "unit": "km",
         "mean": 12, "std": 7, "min": 0, "max": 80, "is_integer": False},
        {"name": "number_of_rooms", "description": "Number of rooms", "unit": "rooms",
         "mean": 4, "std": 1.3, "min": 1, "max": 12, "is_integer": True},
        {"name": "building_age_years", "description": "Age of the building", "unit": "years",
         "mean": 30, "std": 18, "min": 0, "max": 150, "is_integer": True},
        {"name": "crime_rate_index", "description": "Local crime index (0 = none, 100 = very high)",
         "unit": "index", "mean": 40, "std": 15, "min": 0, "max": 100, "is_integer": False},
        {"name": "school_rating", "description": "Quality of nearby schools (1 to 10)", "unit": "rating",
         "mean": 6, "std": 2, "min": 1, "max": 10, "is_integer": False},
    ],
    "base_value": 350,
    "feature_weights": {
        "floor_area_m2": 70,
        "distance_to_city_km": -45,
        "number_of_rooms": 25,
        "building_age_years": -20,
        "crime_rate_index": -30,
        "school_rating": 35,
    },
    "quadratic_feature": "floor_area_m2",
    "quadratic_weight": 15,
    "noise_std": 25,
    "drifting_features": {"floor_area_m2": 1, "distance_to_city_km": 1},
    "seasonal_features": {"building_age_years": 1, "crime_rate_index": 1},
    # After concept drift (e.g. families move in): schools dominate the price,
    # floor area matters less.
    "concept_drift_feature_weights": {
        "floor_area_m2": 25,
        "distance_to_city_km": -15,
        "number_of_rooms": 25,
        "building_age_years": -20,
        "crime_rate_index": -60,
        "school_rating": 90,
    },
}


DELIVERY_TIME_PROFILE = {
    "profile_name": "delivery_time",
    "task_type": "regression",
    "business_description": "A logistics company predicts how long a delivery will take.",
    "target_description": "Total delivery time in hours",
    "features": [
        {"name": "distance_km", "description": "Route distance", "unit": "km",
         "mean": 250, "std": 120, "min": 5, "max": 1500, "is_integer": False},
        {"name": "package_weight_kg", "description": "Weight of the shipment", "unit": "kg",
         "mean": 12, "std": 8, "min": 0.1, "max": 200, "is_integer": False},
        {"name": "traffic_index", "description": "Traffic level on the route (0 = empty, 10 = jammed)",
         "unit": "index", "mean": 5, "std": 2, "min": 0, "max": 20, "is_integer": False},
        {"name": "number_of_stops", "description": "Stops on the route before this delivery",
         "unit": "count", "mean": 6, "std": 3, "min": 1, "max": 40, "is_integer": True},
        {"name": "warehouse_load_percent", "description": "How full the dispatch warehouse is",
         "unit": "percent", "mean": 65, "std": 15, "min": 0, "max": 100, "is_integer": False},
        {"name": "weather_severity", "description": "Bad weather level (0 = clear, 10 = storm)",
         "unit": "index", "mean": 2, "std": 1.2, "min": 0, "max": 10, "is_integer": False},
    ],
    "base_value": 30,
    "feature_weights": {
        "distance_km": 9,
        "package_weight_kg": 1.5,
        "traffic_index": 5,
        "number_of_stops": 4,
        "warehouse_load_percent": 3,
        "weather_severity": 3,
    },
    "quadratic_feature": "traffic_index",
    "quadratic_weight": 2.5,
    "noise_std": 3,
    "drifting_features": {"traffic_index": 1, "weather_severity": 1},
    "seasonal_features": {"package_weight_kg": 1, "number_of_stops": 1},
    # After concept drift (e.g. new routing system): distance matters less,
    # the number of stops and warehouse congestion matter much more.
    "concept_drift_feature_weights": {
        "distance_km": 3,
        "package_weight_kg": 1.5,
        "traffic_index": 5,
        "number_of_stops": 10,
        "warehouse_load_percent": 8,
        "weather_severity": 3,
    },
}


# One dictionary that holds every profile, looked up by its name.
# The order here also gives each profile a fixed number (used for random seeds).
ALL_PROFILES = {
    "credit_default": CREDIT_DEFAULT_PROFILE,
    "customer_churn": CUSTOMER_CHURN_PROFILE,
    "predictive_maintenance": PREDICTIVE_MAINTENANCE_PROFILE,
    "energy_consumption": ENERGY_CONSUMPTION_PROFILE,
    "housing_value": HOUSING_VALUE_PROFILE,
    "delivery_time": DELIVERY_TIME_PROFILE,
}


def get_profile(profile_name):
    """Return the profile dictionary for a profile name."""
    if profile_name not in ALL_PROFILES:
        raise ValueError(f"Unknown profile name: {profile_name}")
    return ALL_PROFILES[profile_name]


def get_profile_number(profile_name):
    """Return a fixed number for each profile (1 to 6), used to build random seeds."""
    profile_number = 1
    for name in ALL_PROFILES:
        if name == profile_name:
            return profile_number
        profile_number = profile_number + 1
    raise ValueError(f"Unknown profile name: {profile_name}")


def get_feature_names(profile_name):
    """Return the list of feature column names for a profile."""
    profile = get_profile(profile_name)
    feature_names = []
    for feature in profile["features"]:
        feature_names.append(feature["name"])
    return feature_names
