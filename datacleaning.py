import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

GELIDIUM_DATA_URL = "https://raw.githubusercontent.com/terlitejaswiniterli-dot/raw-data/refs/heads/main/rawdata.csv"

sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (14, 5)


def fetch_and_inspect_raw_stream(url):
    print("=== STEP 1: FETCHING DATA FROM YOUR GITHUB ===")
    df = pd.read_csv(url)
    
    # Standardize headers to lowercase to prevent capitalization errors
    df.columns = df.columns.str.strip().str.lower()
    
    print(f"Status: Secure connection established successfully.")
    print(f"Dimensions: {df.shape[0]} records, {df.shape[1]} raw attributes.\n")
    
    print("Detected Missing Values Per Feature Matrix:")
    print(df.isnull().sum())
    
    duplicates = df.duplicated().sum()
    print(f"\nDuplicate Records Found: {duplicates}")
    return df

def execute_cleansing_operations(df):
    print("\n=== STEP 2: RUNNING CLEANING & REPAIR ALGORITHMS ===")
    
    df = df.copy()

    if df.duplicated().sum() > 0:
        duplicate_count = df.duplicated().sum()
        df = df.drop_duplicates().copy()  
        print(f" -> Success: Dropped {duplicate_count} duplicate instances.")
    else:
        print(" -> Success: No structural row duplicates detected.")
        
    df['loanamount'] = df['loanamount'].fillna(df['loanamount'].median())
    df['credit_history'] = df['credit_history'].fillna(df['credit_history'].mode()[0])
    df['self_employed'] = df['self_employed'].fillna(df['self_employed'].mode()[0])
    print(" -> Success: Missing records resolved via smart median/mode imputation.")
    
    target_outlier_col = 'applicantincome'
    Q1 = df[target_outlier_col].quantile(0.25)
    Q3 = df[target_outlier_col].quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    df[target_outlier_col] = np.where(df[target_outlier_col] > upper_bound, upper_bound, df[target_outlier_col])
    df[target_outlier_col] = np.where(df[target_outlier_col] < lower_bound, lower_bound, df[target_outlier_col])
    print(f" -> Success: Mitigated outlier skew in '{target_outlier_col}' using IQR capping.")
    df.to_csv("cleaned_gelidium_dataset.csv", index=False)
    print(" -> Final Save: Exported neat dataset to 'cleaned_gelidium_dataset.csv'")
    return df

def generate_eda_dashboard(df):
    print("\n=== STEP 3: CONSTRUCTING THE DATA STORYTELLING VISUALIZATION ===")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    sns.boxplot(data=df, x='loan_status', y='applicantincome', ax=axes[0], palette='Set2', hue='loan_status', legend=False)
    axes[0].set_title('Applicant Income Spread by Approval Status (Outliers Bounded)', fontsize=12, pad=10)
    axes[0].set_xlabel('Loan Approval Status (Y = Approved, N = Rejected)')
    axes[0].set_ylabel('Standardized Income')

    sns.scatterplot(data=df, x='loanamount', y='applicantincome', hue='loan_status', palette='coolwarm', s=80, ax=axes[1])
    axes[1].set_title('Correlation Distribution: Requested Loan Amount vs Income', fontsize=12, pad=10)
    axes[1].set_xlabel('Loan Amount Requested')
    axes[1].set_ylabel('Applicant Income')
    
    plt.tight_layout()
    plt.savefig('thiranex_cleaning_dashboard.png', dpi=300)
    print("✔ Visual report successfully saved as 'thiranex_cleaning_dashboard.png'")
    plt.show()


if __name__ == "__main__":
    print("Initializing Automated Data Cleaning System Execution...\n")
    
    raw_dataframe = fetch_and_inspect_raw_stream(GELIDIUM_DATA_URL)
    
    cleaned_dataframe = execute_cleansing_operations(raw_dataframe)
    
    generate_eda_dashboard(cleaned_dataframe)
    
    print("\nPipeline CompleteE and Executed sucessfully")