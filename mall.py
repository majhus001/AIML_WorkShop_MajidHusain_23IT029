import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

df = pd.read_csv('Mall_Customers.csv')

df["Gender"] = df["Gender"].map({"Female":0,"Male":1})
features = ["Age","Annual Income (k$)","Spending Score (1-100)"]
X = StandardScaler().fit_transform(df[features])
kmeans = KMeans(n_clusters=5, random_state=42)
df["Cluster"] = kmeans.fit_predict(X)

tsne = TSNE(n_components=2, random_state=42)
X_embedded = tsne.fit_transform(X)

plt.scatter(X_embedded[:, 0], X_embedded[:, 1], c=df["Cluster"], cmap='tab10')

plt.title('Customers segmentation using K-Means and t-SNE')
plt.show()
