import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Load data
data = pd.read_csv("data/customers.csv")
features = data[['Age','Income','SpendingScore','PurchaseFrequency']]

# Scale
scaler = StandardScaler()
scaled = scaler.fit_transform(features)

# Apply clustering
kmeans = KMeans(n_clusters=4, random_state=42)
data['Cluster'] = kmeans.fit_predict(scaled)

# Persona profiling
cluster_profile = data.groupby('Cluster').mean()
personas = {}
for cluster_id, row in cluster_profile.iterrows():
    if row['SpendingScore'] > 70 and row['Income'] > 60000:
        personas[cluster_id] = "Luxury Seekers"
    elif row['PurchaseFrequency'] > 12 and row['SpendingScore'] > 50:
        personas[cluster_id] = "Loyal Regulars"
    elif row['Income'] < 40000 and row['SpendingScore'] < 40:
        personas[cluster_id] = "Budget Buyers"
    else:
        personas[cluster_id] = "Occasional Shoppers"

data['Persona'] = data['Cluster'].map(personas)

print(data.head())
sns.scatterplot(x='Income', y='SpendingScore', hue='Persona', data=data, palette='Set2')
plt.title("Customer Segments")
plt.show()
