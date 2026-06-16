import pandas as pd
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder

# adding a seed for code constancy and reproducibility
np.random.seed(42)
# 900 books should be enough
book_nr = 900
# some genres
genres = ['Fantasy', 'Sci-Fi', 'Romance', 'Thriller', 'Mystery', 'Horror', 'Literary']

pages = np.random.randint(150, 900, size=book_nr) # nr of pages
rating = np.round(np.random.uniform(1.0, 5.0, size=book_nr), 2) # ratings from 1 to 5 stars (like on Goodreads)
reviews = np.random.randint(10, 50000, size=book_nr) # number of reviews
is_series = np.random.choice([0, 1], size=book_nr, p=[0.4, 0.6]) # is it part of a series?
year = np.random.randint(1990, 2025, size=book_nr) # publication year
author_fame = np.round(np.random.uniform(0.0, 10.0, size=book_nr), 2) # A lot of readers tend to pick books from well known authors
genre = np.random.choice(genres, size=book_nr) # very important factor for readers
hype_score = rating*10 + np.log1p(reviews)*3 + author_fame*2 + is_series*5 + np.random.normal(0, 4, size=book_nr) # overall pickability rate
hype_score = np.clip(hype_score, 0, 100).round(2) # final score (0->100) rounded to 2 decimals

# actually creating the dataframe with the stuff presented above
data = pd.DataFrame({
    'pages': pages,
    'rating': rating,
    'reviews': reviews,
    'is_series': is_series,
    'year': year,
    'author_fame': author_fame,
    'genre': genre,
    'hype_score': hype_score
})

# what if some books don't have a rating yet?
data.loc[np.random.choice(data.index, size=15, replace=False), 'rating'] = np.nan

# defining the train and test and then saving them as csv (as asked in the PDF)
df_train, df_test = train_test_split(data, test_size=250, random_state=42)
df_train.to_csv('train.csv', index=False)
df_test.to_csv('test.csv', index=False)

print(data.head())
print(data.describe())
print('The data set was successfully generated!')

# Missing values analysis
print('Missing Values Analysis - Train: ')
missing_train = df_train.isnull().sum()
missing_train_pct = (missing_train / len(df_train) * 100).round(2)
missing_df = pd.DataFrame({'count': missing_train, 'percent (%)': missing_train_pct})
print(missing_df[missing_df['count'] > 0])

print('\n')

print('Missing Values - Test :')
missing_test = df_test.isnull().sum()
missing_test_pct = (missing_test / len(df_test) * 100).round(2)
missing_df_test = pd.DataFrame({'count': missing_test, 'percent (%)': missing_test_pct})
print(missing_df_test[missing_df_test['count'] > 0])

# impute with median -> to avoid data loss
rating_median = df_train['rating'].median()
df_train['rating'] = df_train['rating'].fillna(rating_median)
df_test['rating'] = df_test['rating'].fillna(rating_median)
print(f'\nImputed missing ratings with train median: {rating_median}')

print('Train set :')
print(df_train.describe())
print('\n')
print('Test set :')
print(df_test.describe())

# creating the cols for:
numeric_cols = ['pages', 'rating', 'reviews', 'author_fame', 'year', 'hype_score']

fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for i, col in enumerate(numeric_cols):
    axes.flat[i].hist(df_train[col].dropna(), bins=25, color='teal', edgecolor='white')
    axes.flat[i].set_title(col)
plt.suptitle('Distributions - Train Set')
plt.tight_layout()

fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for i, col in enumerate(numeric_cols):
    axes.flat[i].hist(df_test[col].dropna(), bins=25, color='steelblue', edgecolor='white')
    axes.flat[i].set_title(col)
plt.suptitle('Distributions - Test Set')
plt.tight_layout()

fig, axes = plt.subplots(1, 2, figsize=(14, 4))

# genre count
genre_counts = df_train['genre'].value_counts()
axes[0].bar(genre_counts.index, genre_counts.values, color='teal', edgecolor='white')
axes[0].set_title('Genre Distribution - Train')
axes[0].set_xlabel('Genre')
axes[0].set_ylabel('Count')
axes[0].tick_params(axis='x', rotation=30)

# is_series bar
series_counts = df_train['is_series'].value_counts().sort_index()
axes[1].bar(['Standalone (0)', 'Series (1)'], series_counts.values, color=['cornflowerblue', 'darkcyan'], edgecolor='white')
axes[1].set_title('Standalone vs Series - Train')
axes[1].set_ylabel('Count')

plt.tight_layout()
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for i, col in enumerate(numeric_cols):
    axes.flat[i].boxplot(df_train[col].dropna(), patch_artist=True,
                         boxprops=dict(facecolor='teal', alpha=0.6))
    axes.flat[i].set_title(col)
plt.suptitle('Boxplots')
plt.tight_layout()

print('Outlier counts:')
for col in numeric_cols:
    q1 = df_train[col].quantile(0.25)
    q3 = df_train[col].quantile(0.75)
    iqr = q3 - q1
    outliers = df_train[(df_train[col] < q1 - 1.5*iqr) | (df_train[col] > q3 + 1.5*iqr)]
    print(f'  {col}: {len(outliers)} outliers ({len(outliers)/len(df_train)*100:.1f}%)')

# Correlation matrix
plt.figure(figsize=(8, 6))
sns.heatmap(df_train[numeric_cols].corr(), annot=True, fmt='.2f', cmap='RdPu', center=0)
plt.title('Correlation heatmap')
plt.tight_layout()

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
colors = ['steelblue', 'cornflowerblue', 'darkcyan', 'skyblue']
for i, col in enumerate(['rating', 'reviews', 'author_fame', 'pages']):
    valid = df_train[[col, 'hype_score']].dropna()
    axes[i].scatter(valid[col], valid['hype_score'], alpha=0.3, s=8, color=colors[i])
    axes[i].set_xlabel(col)
    axes[i].set_ylabel('hype_score')
plt.suptitle('Feature vs Hype Score - Train Set')
plt.tight_layout()

# building the model
X_train = df_train.drop(columns='hype_score').copy()
X_test = df_test.drop(columns='hype_score').copy()
y_train = df_train['hype_score']
y_test = df_test['hype_score']

# genre encoding to feed the model
le = LabelEncoder()
X_train['genre'] = le.fit_transform(X_train['genre'])
X_test['genre'] = le.transform(X_test['genre'])

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# evaluating stage
print('Model Performance on Test Set:')
print(f'  RMSE  : {np.sqrt(mean_squared_error(y_test, y_pred)):.2f}')
print(f'  MAE   : {mean_absolute_error(y_test, y_pred):.2f}')
print(f'  R^2   : {r2_score(y_test, y_pred):.2f}')

# results
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].scatter(y_test, y_pred, alpha=0.4, s=10)
lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
axes[0].plot(lims, lims, 'r--')
axes[0].set_xlabel('Actual')
axes[0].set_ylabel('Predicted')
axes[0].set_title('Actual vs Predicted')
axes[1].hist(y_test - y_pred, bins=35, color='lavender', edgecolor='white')
axes[1].axvline(0, color='black', linestyle='--')
axes[1].set_title('Residuals')
plt.tight_layout()