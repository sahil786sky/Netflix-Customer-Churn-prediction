import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("netflix_customer_churn.csv")

sns.set_theme(style="darkgrid")

# 1. Churn Distribution
plt.figure(figsize=(5,4))
sns.countplot(x="churned", data=df)
plt.title("Churn Distribution")
plt.savefig("visual_churn_distribution.png")
plt.close()

# 2. Churn by Subscription Type
plt.figure(figsize=(7,4))
sns.countplot(x="subscription_type", hue="churned", data=df)
plt.title("Churn by Subscription Type")
plt.savefig("visual_churn_subscription.png")
plt.close()

# 3. Last Login vs Churn
plt.figure(figsize=(7,4))
sns.boxplot(x="churned", y="last_login_days", data=df)
plt.title("Last Login Days vs Churn")
plt.savefig("visual_login_vs_churn.png")
plt.close()

# 4. Correlation Heatmap (numeric only)
numeric_df = df.select_dtypes(include=['int64', 'float64'])
plt.figure(figsize=(10,8))
sns.heatmap(numeric_df.corr(), annot=False, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("visual_corr_heatmap.png")
plt.close()

print("Visualizations Saved Successfully")
