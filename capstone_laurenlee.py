# ISM2411 Capstone - Finance Dataset Analysis
# Author: Lauren Lee
# Date: 12-06-2026

# Business Questions
# Which industries make the bank money, and which lose it?
# What impact does having a high loan amount have on loan status? 
# Does the interest rate affect the credit score of the business and the profit?

# AI Disclosure: I used ChatGPT to help explain code that either wasn't working or that I didn't understand.

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
# -- 1. Load Finance Dataset

DATA_FILE = "data/capstone_finance.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

# -- 2. Clean Dataset
# Standardize column names
# OBSERVATION: Some column names were capitalized and had spaces
# DECISION: Converting column names to lowercase and use underscores

df.columns = (df.columns.str.lower().str.replace(" ", "_")
)

# Drop rows missing essential identifiers
# OBSERVATION: Some rows were missing essential identifiers
# DECISION: Dropping rows missing essential identifiers to ensure data integrity

df = df.dropna(subset=["loan_id"])

# Parse application_date into datetime format
# OBSERVATION: some application_date values were found to not be in the right format
# DECISION: Converting application_date to datetime so analysis can be performed correctly

df["application_date"] = pd.to_datetime(df["application_date"], errors="coerce")

# Fix loan_amount: remove dollar signs and commas
# OBSERVATION: loan_amount was found with dollar signs and commas
# DECISION: Remove dollar signs and commas from loan_amount so the values can be converted to numeric for analysis

df["loan_amount"] = df["loan_amount"].str.replace("$", "", regex=False)
df["loan_amount"] = df["loan_amount"].str.replace(",", "", regex=False).astype(float)

# Fix profit: remove dollar signs and commas
# OBSERVATION: profit was found with dollar signs and commas
# DECISION: Remove dollar signs and commas from profit so the values can be converted to numeric for analysis

df["profit"] = df["profit"].str.replace("$", "", regex=False)
df["profit"] = df["profit"].str.replace(",", "", regex=False).astype(float)

# Exclude returns (negative profit)
# OBSERVATION: Some profit values were negative
# DECISION: Excluding negative profit values to ensure data integrity

df = df[df["profit"] >= 0]

# Remove impossible values that describe() reveals
# OBSERVATION: Some employees values were found to be 9999, which is most likely a placeholder value
# DECISION: Removing rows with employees equal to 9999 to ensure data integrity

df = df[df["employees"] != 9999]

# Fix industry typos: case and space first then the misspellings
# OBSERVATION: Some industry values had inconsistent casing, spaces, and misspellings
# DECISION: Make all of the industries consistent to ensure accuracy

df["industry"] = df["industry"].str.strip().str.title()
df["industry"] = df["industry"].replace({
    "tech": "technology",
    "health": "healthcare",
    "fin": "finance"
})

# Remove duplicates
# OBSERVATION: I found duplicate loan IDS
# DECISION: Removing any duplicate loan IDS so nothing is counted twice. 

df = df.drop_duplicates(subset="loan_id", keep="first")
print("Clean shape:", df.shape)

# -- 3. Derived Columns
df["revenue"] = df["loan_amount"] * df["profit"]
df["month"] = df["application_date"].dt.month
df["quarter"] = df["application_date"].dt.quarter

# -- 4. Descriptive Analysis
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nProfit by region:")
print(df.groupby("region")["profit"].sum().sort_values(ascending=False))

print("\nLoans by industry:")
print(df["industry"].value_counts())
print("\nLoans by status:")
print(df["loan_status"].value_counts())

# -- 5. Business Question 1
# Which industries make the bank money, and which lose it?

profit_by_industry = df.groupby("industry")["profit"].sum()
profit_by_industry = profit_by_industry.sort_values()

print("\nTotal profit by industry:")
print(profit_by_industry)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=profit_by_industry.reset_index(),
    x="profit",
    y="industry"
)

plt.axvline(0, color="black", linewidth=2)

plt.title("Total Bank Profit by Industry")
plt.xlabel("Total Profit ($)")
plt.ylabel("Industry")

plt.tight_layout()
plt.savefig("profit_by_industry.png")
plt.show()

#I found that Retail makes the most profit and Construction makes the least amount

#-- 6. Business Question 2
# What impact does having a high loan amount have on loan status? 

df["loan_amount_group"] = pd.qcut(
    df["loan_amount"], q=4
)

status_by_amount = pd.crosstab(
    df["loan_amount_group"],
    df["loan_status"],
    normalize="index"
) * 100

print("\nLoan status by loan amount group (%):")
print(status_by_amount)

df["is_default"] = (df["loan_status"] == "Default").astype(int)

default_by_amount = (
    df.groupby("loan_amount_group", observed=True)["is_default"].mean() * 100
)

print("\nDefault rate by loan amount (%):")
print(default_by_amount)

status_by_amount.plot(
    kind="bar",
    stacked=True,
    figsize=(10,6)
)

plt.title("Loan Status by Loan Amount")
plt.xlabel("Loan Amount Group")
plt.ylabel("Percentage of Loans (%)")
plt.legend(title="Loan Status")

plt.tight_layout()
plt.savefig("loan_status_by_amount.png")
plt.show()

# I found that as loan amounts increase, loan status decreass. 

#-- 7. Business Question 3
# Does the interest rate affect the credit score of the business and the profit?

credit_correlation = df["interest_rate"].corr(df["credit_score"])
profit_correlation = df["interest_rate"].corr(df["profit"])

print("\nInterest rate and Credit Score Correlation:")
print(credit_correlation)

print("\nInterest rate and Profit Correlation:")
print(profit_correlation)

plt.figure(figsize=(9, 6))

sns.regplot(
    data=df,
    x="interest_rate",
    y="credit_score"
)

plt.title("Interest Rate vs. Credit Score")
plt.xlabel("Interest Rate (%)")
plt.ylabel("Credit Score")

plt.tight_layout()
plt.savefig("interest_rate_vs_credit_score.png")
plt.show()

plt.figure(figsize=(9, 6))

sns.regplot(
    data=df,
    x="interest_rate",
    y="profit"
)

plt.title("Interest Rate vs. Bank Profit")
plt.xlabel("Interest Rate (%)")
plt.ylabel("Profit ($)")

plt.tight_layout()
plt.savefig("interest_rate_vs_profit.png")
plt.show()

# I found that the higher the credit score, the lower the interest rate and visa versa. The lower the credit score, the higher the interest rate.
# In the second chart I found as interest rate increases, there is less substantial profit. 

#-- 8. Save Clean Data
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")
