

import pandas as pd
import numpy as np

data=pd.read_csv('Mall_Customers.csv')

data.head()

data.tail()

data.shape

data.info()

data.isnull().sum()

data.describe()# overall statistics of the dataset

"""# **We will be using K-Means clustering algorithm**"""

data.columns

X=data[['Annual Income (k$)','Spending Score (1-100)']]

X

from sklearn.cluster import KMeans

kmeans=KMeans()

kmeans.fit(X)

kmeans = KMeans(n_clusters=5)
kmeans.fit_predict(X)

"""# **Elbow method to find the optimal number of clusters**"""

wcss=[]
for i in range(1,11):
  kmeans=KMeans(n_clusters=i)
  kmeans.fit(X)
  wcss.append(kmeans.inertia_)

wcss

import matplotlib.pyplot as plt

plt.plot(range(1,11),wcss)
plt.title('Elbow Method')
plt.xlabel('Number of clusters')
plt.ylabel('WCSS')
plt.show()

"""### From this graph we can say that the optimal number of clusters is 5

# **Model Training**
"""

from sklearn.cluster import KMeans

X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

# Create a KMeans model
kmeans = KMeans(n_clusters=5, random_state=42)

# Fit the model to the data
ymeans=kmeans.fit_predict(X)
ymeans

plt.scatter(X.iloc[ymeans==0,0],X.iloc[ymeans==0,1],s=100,c='red',label="Cluster 1")
plt.scatter(X.iloc[ymeans==1,0],X.iloc[ymeans==1,1],s=100,c='yellow',label="Cluster 2")
plt.scatter(X.iloc[ymeans==2,0],X.iloc[ymeans==2,1],s=100,c='green',label="Cluster 3")
plt.scatter(X.iloc[ymeans==3,0],X.iloc[ymeans==3,1],s=100,c='blue',label="Cluster 4")
plt.scatter(X.iloc[ymeans==4,0],X.iloc[ymeans==4,1],s=100,c='black',label="Cluster 5")
plt.scatter(kmeans.cluster_centers_[:,0],kmeans.cluster_centers_[:,1],s=300,c='cyan',label="Centroids")
plt.title('Clusters of customers')
plt.xlabel(X.columns[0])
plt.ylabel(X.columns[1])
plt.legend()
plt.show()

kmeans.predict([[15,39]])

"""### array[2] means cluster number 3 since cluster index starts with 0

# **Save the model**
"""

import joblib
joblib.dump(kmeans,'customer_segmentation.pkl')

model=joblib.load("customer_segmentation.pkl")

model.predict([[15,39]])