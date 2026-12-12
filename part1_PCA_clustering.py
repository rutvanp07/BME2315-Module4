# BME 2315 Fall 2026, Module 4, Part 1: PCA and clustering of TCGA RNA-seq data (example template)

#%%
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from matplotlib.lines import Line2D
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram

#%% 1. Load data
expression = pd.read_csv('train_expression_log2TPM.csv', index_col=0)  # training TCGA expression data
metadata = pd.read_csv("train_metadata.csv", index_col=0)  # training metadata
hallmarks = pd.read_csv("hallmark_genes_core.csv") # one column per hallmark

#%%  2. Filter genes based on hallmark and samples based on metadata
HALLMARK = "Tissue Invasion and Metastasis"           # column name(s) in hallmark_genes_core.csv
genes = hallmarks[HALLMARK].dropna()        # drop the NA values in hallmark column
X = expression[genes]                       # expression data for selected hallmark
metadata = metadata.loc[X.index]               # match metadata rows to expression rows using the sample ID
keep = metadata["cancer_type"].isin(["LUAD", "LUSC"]) # this line goes through each row of the metadata to check if the cancer type is the lung cancers
metadata = metadata.loc[keep] # reassigns metadata to only include the rows that meet the condition
X = X.loc[metadata.index] # reassigns X to only include the rows that match the filtered metadata

print(f"{X.shape[1]} genes, {X.shape[0]} samples") # print the number of genes and samples
print(f"Selected hallmark: {HALLMARK}")
print(f"Number of cancers analysed: 2. Types of cancers: LUAD, LUSC")
print(f"Number of patient samples with LUAD: {metadata['cancer_type'].eq('LUAD').sum()}, Number of patient samples with LUSC: {metadata['cancer_type'].eq('LUSC').sum()}")
#%% 3. Plot the top 10 most highly expressed genes across samples
top10 = X.mean().nlargest(10).index 
sns.boxplot(data=X[top10], fliersize=0.5)
plt.xlabel("Gene")
plt.ylabel("Expression (log2(TPM))")
plt.xticks(rotation=45)
plt.title("Top 10 most highly expressed genes")
plt.tight_layout()
plt.show()

#%% 4. Perform PCA
Z = StandardScaler().fit_transform(X) # z-score each gene before PCA
pca = PCA(n_components=10) # create PCA model based on selected number of principal components 
PCs = pd.DataFrame(pca.fit_transform(Z), index=X.index, columns=[f"PC{i+1}" for i in range(10)]) # get the PCA scores for each sample and store in a DataFrame
variance_explained = pca.explained_variance_ratio_ * 100   # % variance explained by each PCA

# Bar plot of % variance explained by each PC
plt.bar(PCs.columns, variance_explained)
plt.xlabel("Principal component")
plt.ylabel("% variance explained")
plt.title("Variance explained by each PC")
plt.tight_layout()
plt.show()

print("Total variance explained by PC1 and PC2:", variance_explained[:2].sum())
#%% 5. Make scatterplot of PCA results, colored by metadata category
metadata_label = "cancer_type" # label by cancer_type
plt.figure(figsize=(8, 6))
sns.scatterplot(x=PCs["PC1"], y=PCs["PC2"], hue=metadata[metadata_label], alpha=0.7)
plt.xlabel(f"PC1 ({variance_explained[0]:.1f}%)")
plt.ylabel(f"PC2 ({variance_explained[1]:.1f}%)")
plt.legend(title=metadata_label)
plt.title("PCA of Tissue Invasion and Metastasis Genes")
plt.tight_layout()
plt.show()

#%% 6. Plot the top 5 positive and top 5 negative PC2 loadings because the results of the scatterplot showed seperation of cancer types along PC2
loadings = pd.Series(pca.components_[1], index=X.columns).sort_values()
top_loadings = pd.concat([loadings.head(5), loadings.tail(5)]) # top 5 negative and top 5 positive loadings
top_loadings.plot.barh(figsize=(8,5))
plt.xlabel("PC2 loading")
plt.ylabel("Gene")
plt.title("Genes contributing most to PC2")
plt.tight_layout()
plt.show()

#%% 7. Perform K-means clustering: elbow and silhouette plots to choose K
ks = range(2, 11)
inertia, sil = [], []

for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(PCs)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(PCs, km.labels_))

# Elbow plot
plt.plot(ks, inertia, "o-")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia (within-cluster sum of squares)")
plt.title("Elbow plot")
plt.show()

# Silhouette plot
plt.plot(ks, sil, "o-")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Silhouette score")
plt.title("Silhouette plot")
plt.show()

K = list(ks)[sil.index(max(sil))]

print("Optimal number of clusters:", K)
print("Highest silhouette score:", max(sil))

#%%
# Final k-means model. During fitting, the centroids are updated repeatedly: samples are assigned to the nearest centroid,
# each centroid moves to the mean of its samples, and this repeats until the assignments stop changing.
# After fitting, the centroids are fixed (one row per cluster, one column per PC).
kmeans = KMeans(n_clusters=K, n_init=10, random_state=0).fit(PCs)
km_labels = kmeans.fit_predict(PCs) # cluster labels for each sample

# Scatterplot colored by the k-means clusters
plot_df = PCs[["PC1", "PC2"]].copy()
plot_df["cluster"] = km_labels.astype(str) # convert cluster labels to string for coloring
plt.figure(figsize=(8, 6))

sns.scatterplot(data=plot_df, x="PC1", y="PC2", hue="cluster", palette=sns.color_palette("tab10", K), s=18, alpha=0.7)
centroids = kmeans.cluster_centers_[:, :2]

plt.scatter(centroids[:, 0], centroids[:, 1], marker="X", s=150, color="black", edgecolor="white", label="Centroid", zorder=3) # final centroids
plt.xlabel(f"PC1 ({variance_explained[0]:.1f}%)")
plt.ylabel(f"PC2 ({variance_explained[1]:.1f}%)")
plt.legend(title="Cluster")
plt.title(f"K-means clusters, K = {K}")
plt.tight_layout()
plt.show()

#%% Additonal exploration: plot fraction of cancer types in each cluster 
ct = pd.crosstab(km_labels, metadata[metadata_label], normalize="index")   # each row sums to 1
sns.heatmap(ct, annot=True, fmt=".2f", vmin=0, vmax=1, cmap="Blues")
plt.xlabel("Cancer Type")
plt.ylabel("Cluster")
plt.title("Cancer Type Distribution Within Each Cluster")
plt.show()
# %%
