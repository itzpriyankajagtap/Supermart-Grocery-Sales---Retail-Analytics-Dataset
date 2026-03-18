# ==========================================
# SUPER MART GROCERY SALES - FULL PROJECT
# Author: Priyanka Jagtap
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch

# ==========================================
# 1️⃣ FILE PATH
# ==========================================

file_path = r"C:\Users\itzpr\OneDrive\Desktop\Uminified Mentor\Data Analyst & Data Science\Supermart Grocery Sales - Retail Analytics Dataset\Supermart Grocery Sales - Retail Analytics Dataset.xlsx"

# ==========================================
# 2️⃣ LOAD DATA
# ==========================================

df = pd.read_excel(file_path)

print("Dataset Loaded Successfully!")
print(df.head())

# ==========================================
# 3️⃣ DATA CLEANING
# ==========================================

df.drop_duplicates(inplace=True)
df.dropna(inplace=True)

df['Order Date'] = pd.to_datetime(df['Order Date'])

df['Month_No'] = df['Order Date'].dt.month
df['Year'] = df['Order Date'].dt.year
df['Month'] = df['Order Date'].dt.strftime('%B')

print("Data Cleaning Completed!")

# ==========================================
# 4️⃣ EXPLORATORY DATA ANALYSIS
# ==========================================

# Sales by Category
category_sales = df.groupby("Category")["Sales"].sum()

plt.figure(figsize=(8,5))
category_sales.plot(kind='bar')
plt.title("Sales by Category")
plt.tight_layout()
plt.savefig("category_sales.png")
plt.close()

# Monthly Sales
monthly_sales = df.groupby("Month_No")["Sales"].sum()

plt.figure(figsize=(8,5))
monthly_sales.plot()
plt.title("Monthly Sales Trend")
plt.tight_layout()
plt.savefig("monthly_sales.png")
plt.close()

# Yearly Sales Pie Chart
yearly_sales = df.groupby("Year")["Sales"].sum()

plt.figure(figsize=(6,6))
plt.pie(yearly_sales, labels=yearly_sales.index, autopct='%1.1f%%')
plt.title("Yearly Sales Distribution")
plt.savefig("yearly_sales.png")
plt.close()

# Top 5 Cities
top_cities = df.groupby("City")["Sales"].sum().sort_values(ascending=False).head(5)

plt.figure(figsize=(8,5))
top_cities.plot(kind='bar')
plt.title("Top 5 Cities by Sales")
plt.tight_layout()
plt.savefig("top_cities.png")
plt.close()

print("EDA Charts Generated!")

# ==========================================
# 5️⃣ MACHINE LEARNING MODEL
# ==========================================

le = LabelEncoder()

df['Category'] = le.fit_transform(df['Category'])
df['Sub Category'] = le.fit_transform(df['Sub Category'])
df['City'] = le.fit_transform(df['City'])
df['Region'] = le.fit_transform(df['Region'])
df['State'] = le.fit_transform(df['State'])
df['Month'] = le.fit_transform(df['Month'])

X = df[['Category','Sub Category','City','Region','State','Month_No','Discount','Profit']]
y = df['Sales']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Model Training Completed!")
print("MSE:", mse)
print("R2 Score:", r2)

# ==========================================
# 6️⃣ SAVE EXCEL REPORT (MULTIPLE SHEETS)
# ==========================================

output_excel = "Supermart_Analysis_Output.xlsx"

with pd.ExcelWriter(output_excel) as writer:
    df.to_excel(writer, sheet_name="Cleaned_Data", index=False)
    category_sales.to_excel(writer, sheet_name="Category_Sales")
    monthly_sales.to_excel(writer, sheet_name="Monthly_Sales")
    yearly_sales.to_excel(writer, sheet_name="Yearly_Sales")
    top_cities.to_excel(writer, sheet_name="Top_Cities")

print("Excel File Created!")

# ==========================================
# 7️⃣ GENERATE PDF REPORT
# ==========================================

pdf = SimpleDocTemplate("Supermart_Project_Report.pdf")
elements = []
styles = getSampleStyleSheet()

elements.append(Paragraph("<b>Supermart Grocery Sales Analysis Report</b>", styles['Title']))
elements.append(Spacer(1, 0.5 * inch))

elements.append(Paragraph("Total Records: " + str(len(df)), styles['Normal']))
elements.append(Spacer(1, 0.2 * inch))

elements.append(Paragraph("Model Performance:", styles['Heading2']))
elements.append(Paragraph("Mean Squared Error: " + str(round(mse,2)), styles['Normal']))
elements.append(Paragraph("R2 Score: " + str(round(r2,2)), styles['Normal']))

elements.append(Spacer(1, 0.5 * inch))

elements.append(Paragraph("Conclusion:", styles['Heading2']))
elements.append(Paragraph("The Linear Regression model provides good prediction accuracy for Sales.", styles['Normal']))

pdf.build(elements)

print("PDF Report Generated Successfully!")

print("✅ PROJECT COMPLETED SUCCESSFULLY!")

