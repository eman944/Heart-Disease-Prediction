from pathlib import Path
import sys, json, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.feature_selection import SelectKBest, chi2, RFE
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, classification_report, confusion_matrix,
                             RocCurveDisplay, silhouette_score)
from sklearn.cluster import KMeans, AgglomerativeClustering
from scipy.cluster.hierarchy import linkage, dendrogram
from data_utils import load_heart_data, split_features_target

ROOT = Path(__file__).resolve().parents[1]
RESULTS, MODELS = ROOT/"results", ROOT/"models"
RESULTS.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
df = load_heart_data()
df.to_csv(RESULTS/"cleaned_dataset.csv", index=False)
X, y, numeric, categorical = split_features_target(df)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
preprocessor = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                      ("scaler", StandardScaler())]), numeric),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical)
])
models = {
    "Logistic Regression": LogisticRegression(max_iter=3000, class_weight="balanced"),
    "Decision Tree": DecisionTreeClassifier(random_state=42, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced"),
    "SVM": SVC(probability=True, random_state=42, class_weight="balanced")
}
metrics, fitted = [], {}
for name, model in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test); prob = pipe.predict_proba(X_test)[:,1]
    metrics.append({"Model":name, "Accuracy":accuracy_score(y_test,pred),
                    "Precision":precision_score(y_test,pred,zero_division=0),
                    "Recall":recall_score(y_test,pred,zero_division=0),
                    "F1":f1_score(y_test,pred,zero_division=0),
                    "ROC_AUC":roc_auc_score(y_test,prob)})
    fitted[name] = pipe
    print("\\n", name, "\\n", classification_report(y_test,pred,zero_division=0))
metric_df = pd.DataFrame(metrics).sort_values("ROC_AUC", ascending=False)
metric_df.to_csv(RESULTS/"evaluation_metrics.csv", index=False)
print("\\nTEST METRICS\\n", metric_df.to_string(index=False))

# EDA
plt.figure(figsize=(10,6)); df.hist(figsize=(14,10)); plt.tight_layout()
plt.savefig(RESULTS/"feature_histograms.png", dpi=160); plt.close("all")
plt.figure(figsize=(11,8))
sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", center=0, annot=True, fmt=".2f")
plt.title("Correlation Heatmap"); plt.tight_layout()
plt.savefig(RESULTS/"correlation_heatmap.png", dpi=160); plt.close()
for col in numeric:
    plt.figure(figsize=(6,3)); sns.boxplot(x=df[col]); plt.title(f"Boxplot: {col}")
    plt.tight_layout(); plt.savefig(RESULTS/f"boxplot_{col}.png", dpi=120); plt.close()

# PCA on training data only; use one-hot + standard scaling from the fitted preprocessor.
Xt = preprocessor.fit_transform(X_train)
if hasattr(Xt, "toarray"): Xt = Xt.toarray()
pca = PCA().fit(Xt)
cum = np.cumsum(pca.explained_variance_ratio_)
n_components = int(np.searchsorted(cum, .95) + 1)
pca95 = PCA(n_components=n_components).fit_transform(Xt)
pd.DataFrame({"component":np.arange(1,len(cum)+1),
              "explained_variance_ratio":pca.explained_variance_ratio_,
              "cumulative_variance":cum}).to_csv(RESULTS/"pca_variance.csv", index=False)
plt.figure(figsize=(8,4)); plt.plot(range(1,len(cum)+1),cum,marker="o")
plt.axhline(.95,ls="--",label="95% variance"); plt.xlabel("Number of components")
plt.ylabel("Cumulative explained variance"); plt.legend(); plt.tight_layout()
plt.savefig(RESULTS/"pca_cumulative_variance.png",dpi=160); plt.close()
if pca95.shape[1] >= 2:
    plt.figure(figsize=(7,5)); plt.scatter(pca95[:,0],pca95[:,1],c=y_train,alpha=.75,cmap="coolwarm")
    plt.xlabel("PC1"); plt.ylabel("PC2"); plt.title("PCA projection (training set)")
    plt.tight_layout(); plt.savefig(RESULTS/"pca_scatter.png",dpi=160); plt.close()

# Feature selection: RF importance + RFE + chi-square (on training data only).
feature_names = preprocessor.get_feature_names_out()
rf = RandomForestClassifier(n_estimators=300,random_state=42).fit(Xt,y_train)
imp = pd.DataFrame({"feature":feature_names,"importance":rf.feature_importances_}).sort_values("importance",ascending=False)
imp.to_csv(RESULTS/"feature_importance.csv",index=False)
plt.figure(figsize=(9,6)); sns.barplot(data=imp.head(15),x="importance",y="feature")
plt.title("Random Forest Feature Importance"); plt.tight_layout()
plt.savefig(RESULTS/"feature_importance.png",dpi=160); plt.close()
# RFE on transformed data
rfe = RFE(LogisticRegression(max_iter=3000), n_features_to_select=min(10,Xt.shape[1]))
rfe.fit(Xt,y_train)
pd.DataFrame({"feature":feature_names,"selected_by_rfe":rfe.support_}).to_csv(RESULTS/"rfe_selection.csv",index=False)
# Chi2 requires nonnegative features.
mm = MinMaxScaler()
Xt_nonneg = mm.fit_transform(Xt)
chi_scores, chi_p = chi2(Xt_nonneg,y_train)
pd.DataFrame({"feature":feature_names,"chi2_score":chi_scores,"p_value":chi_p}).sort_values("p_value").to_csv(RESULTS/"chi2_results.csv",index=False)

# Clustering: exploratory, training features only.
k_values = range(2, min(8, len(Xt)-1))
sil = []
for k in k_values:
    labels = KMeans(n_clusters=k,random_state=42,n_init=10).fit_predict(Xt)
    sil.append(silhouette_score(Xt,labels))
best_k = list(k_values)[int(np.argmax(sil))]
km_labels = KMeans(n_clusters=best_k,random_state=42,n_init=10).fit_predict(Xt)
pd.crosstab(pd.Series(km_labels,name="cluster"),pd.Series(y_train.values,name="actual_target")).to_csv(RESULTS/"kmeans_vs_target.csv")
plt.figure(figsize=(7,4)); plt.plot(list(k_values),sil,marker="o"); plt.xlabel("K"); plt.ylabel("Silhouette score")
plt.title("K-Means: silhouette analysis"); plt.tight_layout(); plt.savefig(RESULTS/"kmeans_silhouette.png",dpi=160); plt.close()
Z = linkage(Xt[:min(100,len(Xt))],method="ward")
plt.figure(figsize=(12,5)); dendrogram(Z); plt.title("Hierarchical Clustering Dendrogram (sample)")
plt.tight_layout(); plt.savefig(RESULTS/"dendrogram.png",dpi=160); plt.close()
hc = AgglomerativeClustering(n_clusters=best_k).fit_predict(Xt)
pd.crosstab(pd.Series(hc,name="cluster"),pd.Series(y_train.values,name="actual_target")).to_csv(RESULTS/"hierarchical_vs_target.csv")

# Tuning: GridSearch for logistic regression, RandomizedSearch for Random Forest.
cv = StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
grid = GridSearchCV(Pipeline([("prep",preprocessor),("model",LogisticRegression(max_iter=3000))]),
                    {"model__C":[0.01,0.1,1,10],"model__class_weight":[None,"balanced"]},
                    scoring="roc_auc",cv=cv,n_jobs=-1)
grid.fit(X_train,y_train)
rand = RandomizedSearchCV(Pipeline([("prep",preprocessor),("model",RandomForestClassifier(random_state=42))]),
                          {"model__n_estimators":[100,200,300,500],
                           "model__max_depth":[None,3,5,8,12],
                           "model__min_samples_split":[2,5,10],
                           "model__min_samples_leaf":[1,2,4],
                           "model__class_weight":[None,"balanced"]},
                          n_iter=20,scoring="roc_auc",cv=cv,random_state=42,n_jobs=-1)
rand.fit(X_train,y_train)
candidates = [("Tuned Logistic Regression",grid.best_estimator_),
              ("Tuned Random Forest",rand.best_estimator_)]
best_name,best_pipe = max(candidates,key=lambda z:roc_auc_score(y_test,z[1].predict_proba(X_test)[:,1]))
best_pred = best_pipe.predict(X_test); best_prob = best_pipe.predict_proba(X_test)[:,1]
with open(RESULTS/"tuning_summary.txt","w") as f:
    f.write(f"GridSearch best params: {grid.best_params_}\\nGridSearch CV AUC: {grid.best_score_:.4f}\\n")
    f.write(f"RandomizedSearch best params: {rand.best_params_}\\nRandomizedSearch CV AUC: {rand.best_score_:.4f}\\n")
    f.write(f"Selected by held-out test AUC: {best_name}\\n")
    f.write(classification_report(y_test,best_pred,zero_division=0))
joblib.dump(best_pipe,MODELS/"final_model.pkl")
with open(MODELS/"model_metadata.json","w") as f:
    json.dump({"model_name":best_name,"features":list(X.columns),
               "positive_class":"heart disease (original target > 0)",
               "random_state":42},f,indent=2)
RocCurveDisplay.from_predictions(y_test,best_prob)
plt.title(f"ROC Curve — {best_name}"); plt.tight_layout()
plt.savefig(RESULTS/"roc_curve.png",dpi=160); plt.close()
sns.heatmap(confusion_matrix(y_test,best_pred),annot=True,fmt="d",cmap="Blues")
plt.title("Confusion Matrix"); plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.tight_layout(); plt.savefig(RESULTS/"confusion_matrix.png",dpi=160); plt.close()
print(f"\\nSaved best pipeline: {MODELS/'final_model.pkl'}")
