from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt


# make_blobs is used to generated clustered data


# _ is used to ignore the true labels
X, _ = make_blobs(
    n_samples = 300, # number of data points i need
    centers = 3, # how many clusters i want
    random_state = 1234 # seed
)

# 300 examples each with 2 dimensions
print("shape of X :", X.shape) # (300, 2)


model = KMeans(
    n_clusters = 3,
    random_state=42,
    n_init="auto" # number of full runs of K-means from scratch (different random starts)
)

model.fit(X)

# assigned cluster for each example the model trained on
labels = model.labels_

centroids = model.cluster_centers_

# (3, 2) 3 centroids with 2 dims (x coordinate and y coordinate)
print("centroid shape :", centroids.shape)

# Plot

# * Column 0 = first feature = x-coordinate
# * Column 1 = second feature = y-coordinate
# c=labels -> same label = same color
plt.scatter(X[:,0], X[:,1], c=labels)

plt.scatter(
    centroids[:,0], # x-coordinate of centroid
    centroids[:,1], # y-coordinate of centroid
    marker='X',
    s=200 # size
)

plt.show()
