import pandas as pd
import numpy as np
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, SimpleImputer
from xgboost import XGBRegressor
from sklearn.preprocessing import StandardScaler
import warnings
from IPython.display import display, HTML
warnings.filterwarnings('ignore')

# --- CONFIGURATION CONSTANTS ---
# Define the maximum missingness threshold for a column to be automatically imputed
MAX_MISSING_THRESHOLD = 0.30  # 10%
# Define the minimum number of rows required in the filtered industry dataset for reliable MICE imputation
MIN_ROW_THRESHOLD = 10 

# Define the established stratification criteria (Sector 2 is assumed constant for industrial data)
TARGET_SECTOR = 2
# TARGET_ISIC_5D is now passed by the user

# --- HELPER FUNCTIONS ---

def clean_and_standardize_data(df):
    """
    Standardizes missing value representation:
    1. Replaces ' -   ' (text placeholder) with NaN.
    2. Replaces recorded '0' values in financial columns with NaN (domain-specific assumption).
    """
    print("-> Standardizing missing values (' -   ' and 0) to NaN...")
    
    df = df.replace(' -   ', np.nan)
    
    # Identify numerical columns (typically all columns except the first few metadata ones)
    # Based on the ASI data structure, columns after index 8 are usually the numerical ones.
    numerical_cols = df.columns[8:] 

    for col in numerical_cols:
        try:
            # Coerce the column to numeric, errors='coerce' turns non-numeric to NaN
            df[col] = pd.to_numeric(df[col], errors='coerce')
            # Replace true zeros with NaN based on the domain assumption for financial data
            # NOTE: This is the critical step that increases NaNs for MICE to impute
            df[col] = df[col].replace(0, np.nan)
        except Exception as e:
            # Handle non-numeric columns if the index slice was too broad
            pass
            
    return df

def apply_stratification_filters(df, sector_code, isic_5d_code):
    """
    Filters the DataFrame to the specific sector and industry (ISIC_5D).
    """
    print(f"-> Filtering data to Sector: {sector_code}, ISIC_5D: {isic_5d_code}")
    
    # Ensure Q5 and Q13SLSIC_5D are correctly typed for filtering
    try:
        df['Q5'] = pd.to_numeric(df['Q5'], errors='coerce').astype('Int64')
        df['Q13SLSIC_5D'] = pd.to_numeric(df['Q13SLSIC_5D'], errors='coerce').astype('Int64')
    except AttributeError:
        print("WARNING: Q5 or Q13SLSIC_5D columns might be missing or incorrectly named.")

    df_filtered = df[
        (df['Q5'] == sector_code) & 
        (df['Q13SLSIC_5D'] == isic_5d_code)
    ].copy()
    
    print(f"-> Filtered dataset size: {len(df_filtered)} rows")
    return df_filtered

def automated_mice_imputation_system(df_filtered, target_col,
                                     max_missing_threshold=MAX_MISSING_THRESHOLD,
                                     min_row_threshold=MIN_ROW_THRESHOLD):

    print("\n--- AUTOMATED IMPUTATION START ---")
    
    # 1. Row Count Validation
    current_rows = len(df_filtered)
    if current_rows < min_row_threshold:
        print(f"❌ Not enough rows ({current_rows}) for MICE. Minimum required: {min_row_threshold}.")
        return df_filtered

    # 2. Target Column Exists Check
    if target_col not in df_filtered.columns:
        print(f"❌ Target column '{target_col}' not found.")
        return df_filtered

    # --- Save Original Missing Mask BEFORE Imputation ---
    # We need to know which values were originally NaN in the filtered subset.
    original_nan_mask = df_filtered[target_col].isna().copy()

    # 3. Select numeric columns
    all_numerical_cols = df_filtered.select_dtypes(include=np.number).columns.tolist()
    if target_col not in all_numerical_cols:
         print(f"❌ Target column '{target_col}' is not a numerical type.")
         return df_filtered
         
    df_numeric = df_filtered[all_numerical_cols].copy()

    # 4. Missing Percentage Validation (for the target column)
    missing_pct = df_numeric[target_col].isna().mean()
    if missing_pct == 0:
        print(f"✔ '{target_col}' has no missing values. No imputation needed.")
        return df_filtered
    
    if missing_pct > max_missing_threshold:
        print(f"❌ Missingness {missing_pct:.2%} exceeds threshold ({max_missing_threshold:.0%}).")
        return df_filtered
    
    # --- Safety Fix: Remove invalid predictor columns BEFORE SCALING/MICE ---
    # 1. Remove all-NaN columns
    all_nan_cols = df_numeric.columns[df_numeric.isna().all()].tolist()
    if all_nan_cols:
        print(f"-> Removing {len(all_nan_cols)} columns that are all-NaN: {all_nan_cols}")
        df_numeric = df_numeric.drop(columns=all_nan_cols)

    # 2. Remove zero-variance columns (after dropping all-NaN to prevent errors)
    zero_var_cols = df_numeric.columns[df_numeric.std() == 0].tolist()
    if zero_var_cols:
        print(f"-> Removing {len(zero_var_cols)} zero-variance columns: {zero_var_cols}")
        df_numeric = df_numeric.drop(columns=zero_var_cols)

    # Updated predictor list
    predictor_cols = df_numeric.columns.tolist()

    print(f"-> Final predictor count for MICE: {len(predictor_cols)} columns")

    # Display information
    isic_code_display = "Unknown"
    if 'Q13SLSIC_5D' in df_filtered.columns and not df_filtered['Q13SLSIC_5D'].empty:
        isic_code_display = df_filtered['Q13SLSIC_5D'].iloc[0]

    print(f"🎯 Imputation Target: Column '{target_col}' (Missing: {missing_pct:.2%}) in ISIC_5D: {isic_code_display}")
    
    # 5. SCALE
    scaler = StandardScaler()
    
    df_scaled = pd.DataFrame(
        scaler.fit_transform(df_numeric[predictor_cols]),
        columns=predictor_cols,
        index=df_numeric.index
    )

    # 6. MICE IMPUTER SETUP
    mice_estimator = XGBRegressor(
        n_estimators=10,
        random_state=42,
        n_jobs=-1,
        verbosity=0
    )

    imputer = IterativeImputer(
        estimator=mice_estimator,
        initial_strategy='mean',
        max_iter=10,
        random_state=42
    )

    # 7. FIT + TRANSFORM
    df_imputed_scaled_array = imputer.fit_transform(df_scaled)

    df_imputed_scaled = pd.DataFrame(
        df_imputed_scaled_array,
        columns=predictor_cols,
        index=df_scaled.index
    )

    # 8. INVERSE SCALING
    df_imputed = pd.DataFrame(
        scaler.inverse_transform(df_imputed_scaled),
        columns=predictor_cols,
        index=df_imputed_scaled.index
    )

    # 9. Update original df
    nan_idx = df_filtered[target_col].isna()
    imputed_count = nan_idx.sum()

    if target_col in df_imputed.columns:
        df_filtered.loc[nan_idx, target_col] = df_imputed.loc[nan_idx, target_col]
        print(f"Imputation complete. {imputed_count} values imputed.")
    else:
        print(f"❌ IMPUTATION FAILED: Target column '{target_col}' was excluded from MICE (100% missing).")
        return df_filtered

    print("--- AUTOMATED IMPUTATION END ---\n")
    
    # Attach the mask to the DataFrame for the display step
    df_filtered['IMPUTED_MASK'] = original_nan_mask
    
    return df_filtered

def run_automated_system_user_input(file_path, isic_5d_code, target_col):
    """
    Main function to run the full automated imputation process with user-provided inputs.
    Handles both CSV and Excel file formats.
    """
    print(f"Starting system for file: {file_path}")
    print(f"Target ISIC: {isic_5d_code}, Target Column: {target_col}")
# --- Load File ---
    try:
        if file_path.lower().endswith(".csv"):
            df_original = pd.read_csv(file_path)
        else:
            df_original = pd.read_excel(file_path)
    except Exception as e:
        print(f"ERROR loading file: {e}")
        return None
# --- Clean ---
    df_cleaned = clean_and_standardize_data(df_original.copy())
# --- Filter ---
    df_filtered = apply_stratification_filters(df_cleaned, TARGET_SECTOR, isic_5d_code)
# --- Imputation ---
    # The output df_final now contains the 'IMPUTED_MASK' column
    df_final = automated_mice_imputation_system(df_filtered, target_col)

    if df_final is not None:
        output_file = f"ASI_{isic_5d_code}_{target_col}_IMPUTED.csv"
        df_final.to_csv(output_file, index=False)

    return df_final

# --- STYLING FUNCTION ---

def highlight_imputed_values(df_to_style, target_col):
    """
    Applies conditional formatting to highlight imputed values.
    Requires the DataFrame to have an 'IMPUTED_MASK' boolean column.
    """
    if 'IMPUTED_MASK' not in df_to_style.columns:
        return df_to_style # Return without styling if mask is missing

    def color_imputed(series):
        # Create a series of CSS strings (one for each cell in the series/row)
        is_imputed = series['IMPUTED_MASK']
        
        # Default style is an empty string
        style = [ '' ] * len(series)
        
        # Apply the highlight style to the target column if the mask is True
        if is_imputed:
            # Highlight only the target cell:
            idx = series.index.get_loc(target_col)
            style[idx] = 'background-color: #fce4ec; color: #880e4f; font-weight: bold;' # Pink/Red highlight

        return style

    # Apply the styling row-wise (axis=1) and hide the temporary mask column
    styled_df = df_to_style.style.apply(color_imputed, axis=1).hide(axis='columns', subset=['IMPUTED_MASK'])
    
    return styled_df


