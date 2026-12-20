import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.metrics import (accuracy_score,classification_report,confusion_matrix,ConfusionMatrixDisplay,roc_auc_score,average_precision_score)
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

#  dataset

df = pd.read_csv("hotel_bookings.csv")


print("Original dataset:", df.shape)

#  Data cleaning

df["children"] = df["children"].fillna(0)
df["babies"] = df["babies"].fillna(0)
df["country"] = df["country"].fillna("Unknown")

# Remove bookings without guests

df = df[(df["adults"] + df["children"] + df["babies"]) > 0].copy()

#Feature engineering

df["total_guests"] = (df["adults"] +df["children"] +df["babies"])

df["total_nights"] = ( df["stays_in_weekend_nights"] + df["stays_in_week_nights"])




#Feature selection

numeric_features = [
    "lead_time",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "total_guests",
    "total_nights"
]

categorical_features = [
    "hotel",
    "arrival_date_month",
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "deposit_type",
    "customer_type"
]

features = numeric_features + categorical_features

X = df[features]
y = df["is_canceled"]

print("\nDataset shape:", X.shape)





# Exploratory Data Analysis (EDA)

print("\nDataset Information:")
df.info()

print("\nNumerical Statistics:")
print(df[numeric_features].describe().round(2).T)

print("\nCategorical Statistics:")
print(df[categorical_features].describe().T)

print("\nCancellation Distribution:")
print(df["is_canceled"].value_counts())

print("\nCancellation Percentages:")
print(df["is_canceled"].value_counts(normalize=True) * 100)




cancellation_counts = df["is_canceled"].value_counts().sort_index()

plt.figure(figsize=(7, 7))

plt.pie(cancellation_counts,labels=["Not Canceled", "Canceled"],colors=["#D4B896", "#722F37"],autopct="%1.2f%%",startangle=90, explode=[0, 0.03])

plt.title("Hotel Booking Cancellation Distribution")
plt.tight_layout()
plt.show()





hotel_cancellation = df.groupby("hotel")["is_canceled"].mean() * 100

print("\nCancellation Rate by Hotel:")
print(hotel_cancellation.round(2))

hotel_cancellation.plot(kind="bar", color=["#722F37", "#D4B896"], figsize=(8, 5))

plt.title("Cancellation Rate by Hotel Type")
plt.xlabel("Hotel Type")
plt.ylabel("Cancellation Rate (%)")
plt.xticks(rotation=0)
plt.ylim(0, 100)
plt.tight_layout()
plt.show()





months = ["January", "February", "March",  "April", "May", "June", "July", "August", "September", "October", "November", "December"]

monthly_cancellation = (df.groupby("arrival_date_month")["is_canceled"].mean() .reindex(months) * 100)

print("\nCancellation Rate by Month:")
print(monthly_cancellation.round(2))

monthly_cancellation.plot(kind="bar",color="#B76E79",figsize=(12, 5))

plt.title("Cancellation Rate by Arrival Month")
plt.xlabel("Month")
plt.ylabel("Cancellation Rate (%)")
plt.xticks(rotation=45)
plt.ylim(0, 100)
plt.tight_layout()
plt.show()




plt.figure(figsize=(10, 5))

plt.hist( df[ "lead_time"],bins=40,color="#D4B896", edgecolor="black",alpha=0.8)

plt.title("Lead Time Distribution")
plt.xlabel("Lead Time (Days)")
plt.ylabel("Number of Bookings")
plt.tight_layout()
plt.show()





previous_cancellation = df.groupby(df["previous_cancellations"] > 0)["is_canceled"].mean() * 100

previous_cancellation.index = [ "No Previous Cancellations", "Previous Cancellations"]

print("\nCancellation Rate by Previous Cancellations:")
print(previous_cancellation.round(2))

previous_cancellation.plot( kind="bar", color=["#722F37", "#D4B896"], figsize=(9, 5))

plt.title("Cancellation Rate by Previous Cancellations")
plt.xlabel("Cancellation History")
plt.ylabel("Cancellation Rate (%)")
plt.xticks(rotation=0)
plt.ylim(0, 100)
plt.tight_layout()
plt.show()






#  train/test split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1, stratify=y)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# Preprocessing

preprocessor = ColumnTransformer([
     ("numeric",SimpleImputer( strategy="median"),numeric_features ), 
     ("categorical", OneHotEncoder(handle_unknown="ignore"),  categorical_features)])


lr_preprocessor = ColumnTransformer([
     ("numeric", Pipeline([ ("imputer", SimpleImputer(strategy="median")),("scaler", StandardScaler()) ]), numeric_features),
     ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features)])

# random Forest

model = RandomForestClassifier(n_estimators=200, max_depth=25, min_samples_split=2,  min_samples_leaf=2, random_state=1,n_jobs=1,class_weight="balanced")

pipeline = Pipeline([("preprocessing", preprocessor),  ("model", model)  ])



# Decision Tree

dt_model = DecisionTreeClassifier(max_depth=25, min_samples_split=2, min_samples_leaf=2 ,random_state=1 ,class_weight="balanced")

dt_pipeline = Pipeline([("preprocessing", clone(preprocessor)),("model", dt_model)])

# log reg 

lr_model = LogisticRegression( max_iter=1000,class_weight="balanced",random_state=1)

lr_pipeline = Pipeline([("preprocessing", lr_preprocessor), ("model", lr_model)])

#  Training

pipeline.fit(X_train, y_train)
dt_pipeline.fit(X_train, y_train)
lr_pipeline.fit(X_train, y_train)

# Predictions

y_pred = pipeline.predict(X_test)
y_prob = pipeline.predict_proba(X_test)[:, 1]

dt_y_pred = dt_pipeline.predict(X_test)
dt_y_prob = dt_pipeline.predict_proba(X_test)[:, 1]

lr_y_pred = lr_pipeline.predict(X_test)
lr_y_prob = lr_pipeline.predict_proba(X_test)[:, 1]

# Evaluation


print("\n Random Forest")

print("\nTraining Accuracy:", pipeline.score(X_train, y_train))
print("Testing Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test,y_pred ))
print("ROC-AUC:", roc_auc_score(y_test, y_prob))
print("Average Precision:", average_precision_score(y_test, y_prob))



print("\n Decision Tree")

print("\nTraining Accuracy:",dt_pipeline.score(X_train, y_train))
print("Testing Accuracy:",accuracy_score(y_test, dt_y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, dt_y_pred))
print("\nClassification Report:")
print(classification_report(y_test, dt_y_pred))
print("ROC-AUC:",    roc_auc_score(y_test, dt_y_prob))
print("Average Precision:", average_precision_score(y_test, dt_y_prob))



print("\n Logistic Regression")

print("\nTraining Accuracy:", lr_pipeline.score(X_train, y_train))
print("Testing Accuracy:",  accuracy_score(y_test, lr_y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, lr_y_pred))
print("\nClassification Report:")
print(classification_report(y_test, lr_y_pred))
print("ROC-AUC:",roc_auc_score(y_test, lr_y_prob))
print("Average Precision:",average_precision_score(y_test, lr_y_prob))

# Feature importance

feature_names = pipeline.named_steps ["preprocessing"].get_feature_names_out()
importance = pd.Series(pipeline.named_steps["model"].feature_importances_,index=feature_names).sort_values(ascending=False)
print("\nTop 15 Feature Importances:")
print(importance.head(15))


dt_features = dt_pipeline.named_steps[ "preprocessing"].get_feature_names_out()
dt_importances = dt_pipeline.named_steps[ "model"].feature_importances_
dt_importance = pd.Series( dt_importances, index=dt_features)
print("\nTop 15 Decision Tree Feature Importances:")
print(dt_importance.nlargest(15))


lr_features = lr_pipeline.named_steps[ "preprocessing"].get_feature_names_out()
lr_coefficients = lr_pipeline.named_steps[    "model"].coef_[0]
lr_importance = pd.Series(   lr_coefficients, index=lr_features)
top_coefficients = lr_importance.loc[ lr_importance.abs().nlargest(15).index]
print("\nTop 15 Logistic Regression Coefficients:")
print(top_coefficients)

# Confusion matrix visualization

ConfusionMatrixDisplay.from_predictions( y_test, y_pred, display_labels=["Not Canceled", "Canceled"], cmap="pink",values_format="d")
plt.title("Random Forest - Confusion Matrix")
plt.tight_layout()
plt.show()


ConfusionMatrixDisplay.from_predictions(y_test, dt_y_pred, display_labels=["Not Canceled", "Canceled"], cmap="Reds",   values_format="d")
plt.title("Decision Tree - Confusion Matrix")
plt.tight_layout()
plt.show()


ConfusionMatrixDisplay.from_predictions(  y_test, lr_y_pred,display_labels=["Not Canceled", "Canceled"],cmap="YlOrBr",values_format="d")
plt.title("Logistic Regression - Confusion Matrix")
plt.tight_layout()
plt.show()

# Feature importance visualization

plt.figure(figsize=(10, 7))

importance.head(15).sort_values().plot(kind="barh",color="#722F37")

plt.title("Top 15 Feature Importances")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()



plt.figure(figsize=(10, 6))

dt_importance.nlargest(15).sort_values().plot( kind="barh",color="#B76E79")

plt.title("Decision Tree - Feature Importance")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()




plt.figure(figsize=(10, 6))

top_coefficients.sort_values().plot(  kind="barh",color="#D4B896")

plt.axvline(0, color="black")
plt.title ("Logistic Regression - Coefficients" )
plt.xlabel("Coefficient")
plt.tight_layout ()
plt.show()





results = pd.DataFrame({"Model": [ "Random Forest", "Decision Tree",  "Logistic Regression" ],
    "Accuracy": [  accuracy_score(y_test, y_pred), accuracy_score(y_test, dt_y_pred), accuracy_score(y_test, lr_y_pred)],
    "Precision": [  precision_score(y_test, y_pred), precision_score(y_test, dt_y_pred),  precision_score(y_test, lr_y_pred) ],
    "Recall": [recall_score(y_test, y_pred), recall_score(y_test, dt_y_pred),  recall_score(y_test, lr_y_pred) ],
    "F1-score": [f1_score(y_test, y_pred),f1_score(y_test, dt_y_pred), f1_score(y_test, lr_y_pred)],
    "ROC-AUC": [roc_auc_score(y_test, y_prob),roc_auc_score(y_test, dt_y_prob),  roc_auc_score(y_test, lr_y_prob) ]})

print("\nModel Comparison:")
print(results.round(4))


results.set_index("Model").T.plot( kind="bar",figsize=(12, 6),color=["#722F37", "#B76E79", "#D4B896"], width=0.75)

plt.title("Classification Models Comparison")
plt.xlabel("Evaluation Metrics")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend()
plt.tight_layout()
plt.show()






# K-Means Clustering

clustering_features = [
    "lead_time",
    "total_nights",
    "total_guests",
    "previous_cancellations",
    "previous_bookings_not_canceled"]

X_cluster = df[clustering_features].copy()
print("\nClustering Dataset:")
print(X_cluster.head())
print("\nClustering Dataset Shape:")
print(X_cluster.shape)
print("\nMissing Values:")
print(X_cluster.isnull().sum())
print("\nClustering Statistics:")
print(X_cluster.describe())

# Standard Scaler
cluster_scaler = StandardScaler()
X_cluster_scaled = cluster_scaler.fit_transform(X_cluster)


#Elbow Method , Silhouette Scor
inertias = []
silhouette_scores = []

K = range(2, 11)

for k in K:

    kmeans = KMeans(n_clusters=k, random_state=1, n_init=10)
    labels = kmeans.fit_predict(X_cluster_scaled)
    inertias.append(kmeans.inertia_)
    score = silhouette_score(  X_cluster_scaled, labels,sample_size=10000,  random_state=1 )
    silhouette_scores.append(score)

    print("Clusters:", k, "Silhouette Score:", score)

plt.figure(figsize=(8, 5))
plt.plot(K, inertias, marker="o", color="#292929")
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.xticks(list(K))
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


plt.figure(figsize=(8, 5))
plt.plot(K, silhouette_scores, marker="o", color="#292929")
plt.title("Silhouette Score")
plt.xlabel("Number of Clusters")
plt.ylabel("Silhouette Score")
plt.xticks(list(K))
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


#K-Means

best_k = 6
print("\nBest K:", best_k)
kmeans = KMeans( n_clusters=best_k, random_state=1, n_init=10)
df["cluster"] = kmeans.fit_predict(X_cluster_scaled)


cluster_summary = df.groupby("cluster")[clustering_features].mean()
cluster_summary["booking_count"] = df.groupby("cluster").size()
cluster_summary["cancellation_rate"] = ( df.groupby("cluster")["is_canceled"].mean() * 100)

print("\nCluster Summary:")
print(cluster_summary.round(2).to_string())



plt.figure(figsize=(10, 6))

plt.scatter(df["lead_time"], df["total_nights"],  c=df["cluster"],  cmap="Set2",   alpha=0.4, s=10)

plt.title("Hotel Booking Clusters")
plt.xlabel("Lead Time")
plt.ylabel("Total Nights")
plt.colorbar(label="Cluster")
plt.tight_layout()
plt.show()


cluster_summary["cancellation_rate"].plot( kind="bar", color="#722F37", figsize=(8, 5))

plt.title("Cancellation Rate per Cluster")
plt.xlabel("Cluster")
plt.ylabel("Cancellation Rate (%)")
plt.xticks(rotation=0)
plt.ylim(0, 100)
plt.tight_layout()
plt.show()