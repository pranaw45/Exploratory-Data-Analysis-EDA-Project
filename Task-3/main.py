import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df=pd.read_csv("Task-3/data/ds_salaries.csv")
print("Dataset loaded successfully")

print(df.head())
print(df.info())
print(df.shape)
print(df.describe(include='all'))
print(df.isnull().sum())

# fill numeric missing value
numeric_cols=df.select_dtypes(include=['number']).columns
df[numeric_cols]=df[numeric_cols].fillna(
    df[numeric_cols].median()
)

# fill text missing values
text_cols=df.select_dtypes(include=['object']).columns
df[text_cols]=df[text_cols].fillna("Unknown")

# remove duplicate
before=df.shape[0]
df.drop_duplicates(inplace=True)
after=df.shape[0]

print(f"\nDuplicate removed: {before - after}")

df.to_csv("Task-3/data/cleaned_salary.csv",index="False")
print("Cleaned dataset saved!")

# salary distribution

plt.figure(figsize=(8,5))
df["salary_in_usd"].hist(bins=30)
plt.title("Salary Distribution")
plt.xlabel("salary in usd")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("Task-3/outputs/salary_distribution.png")
plt.show()

# top 10 job titles
plt.figure(figsize=(10,5))
df["job_title"].value_counts().head(10).plot(kind="bar")
plt.title("Top 10 job titles")
plt.xlabel("Job title")
plt.ylabel("count")
plt.savefig("Task-3/outputs/top_job_title.png")
plt.show()

# correlation 

corr=df.corr(numeric_only=True)
plt.figure(figsize=(8,6))
sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm"
)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("Task-3/outputs/correlation_heatmap.png")
plt.show()

# insights report
with open(
    "Task-3/outputs/insights_report.txt",
    "w"
) as f:
    f.write("EDA Insights report\n")
    f.write("===================\n")
    f.write(f"Rows: {df.shape[0]}\n")
    f.write(f"Columns: {df.shape[1]}\n")
    f.write("Missing values handled\n")
    f.write("Duplicate removed\n")
print("\nEDA completed successfully!")
print("Check output folder.")