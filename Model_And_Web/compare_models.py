"""
10-Model LOOCV Comparison — Cell to add in model.ipynb (Google Colab)
Run this AFTER Cell 4 (Feature Engineering).
Saves comparison_results.json to Google Drive SAVE_PATH.
"""

# ── Extra imports (add these to Cell 1 of model.ipynb) ───────────────────────
import time
import json
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

# ── Model factory ─────────────────────────────────────────────────────────────
MODEL_NAMES = [
    "KNN", "Decision Tree", "Naive Bayes", "Logistic Regression",
    "SVM (RBF)", "Random Forest", "Extra Trees", "Gradient Boosting",
    "MLP Neural Network", "Voting Ensemble",
]

def make_model(name):
    if name == "KNN":
        return KNeighborsClassifier(n_neighbors=5)
    if name == "Decision Tree":
        return DecisionTreeClassifier(max_depth=10, class_weight='balanced', random_state=42)
    if name == "Naive Bayes":
        return GaussianNB()
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    if name == "SVM (RBF)":
        return SVC(kernel='rbf', C=10, gamma='scale', class_weight='balanced',
                   probability=True, random_state=42)
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=200, class_weight='balanced',
                                      max_features='sqrt', random_state=42, n_jobs=-1)
    if name == "Extra Trees":
        return ExtraTreesClassifier(n_estimators=200, class_weight='balanced',
                                    random_state=42, n_jobs=-1)
    if name == "Gradient Boosting":
        return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200,
                                               max_depth=5, random_state=42)
    if name == "MLP Neural Network":
        return MLPClassifier(hidden_layer_sizes=(256, 128, 64), max_iter=500,
                             random_state=42, early_stopping=True)
    if name == "Voting Ensemble":
        return VotingClassifier(estimators=[
            ('svm', SVC(kernel='rbf', C=10, gamma='scale', class_weight='balanced',
                        probability=True, random_state=42)),
            ('rf',  RandomForestClassifier(n_estimators=200, class_weight='balanced',
                                           max_features='sqrt', random_state=42, n_jobs=-1)),
            ('et',  ExtraTreesClassifier(n_estimators=200, class_weight='balanced',
                                         random_state=42, n_jobs=-1)),
            ('gbm', HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200,
                                                    max_depth=5, random_state=42)),
        ], voting='soft', n_jobs=-1)
    raise ValueError(f"Unknown model: {name}")


# ── LOOCV runner for all 10 models ───────────────────────────────────────────
def run_comparison_loocv(X, y, task_name, n_copies=80):
    loo = LeaveOneOut()
    task_results = {}
    print(f"\n{'='*65}")
    print(f"  TASK: {task_name}  |  Samples: {len(y)}  |  Classes: {len(np.unique(y))}")
    print(f"{'='*65}")

    for idx, model_name in enumerate(MODEL_NAMES):
        print(f"\n  [{idx+1}/10] {model_name} ...")
        y_true_all, y_pred_all = [], []
        t0 = time.time()

        for fold, (train_idx, test_idx) in enumerate(loo.split(X)):
            X_tr_aug, y_tr_aug = build_augmented_arrays(
                X[train_idx], y[train_idx], n_copies=n_copies)
            X_tr_feat = add_features_array(X_tr_aug)
            X_te_feat = add_features_array(X[test_idx])

            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr_feat)
            X_te_s = scaler.transform(X_te_feat)

            clf = make_model(model_name)
            clf.fit(X_tr_s, y_tr_aug)
            pred = clf.predict(X_te_s)
            y_true_all.append(str(y[test_idx][0]))
            y_pred_all.append(str(pred[0]))

            if (fold + 1) % 10 == 0:
                run_acc = accuracy_score(y_true_all, y_pred_all)
                print(f"    Fold {fold+1:3d}/{len(y)} — running acc: {run_acc:.4f}")

        elapsed = time.time() - t0
        acc = accuracy_score(y_true_all, y_pred_all)
        task_results[model_name] = {
            "accuracy":    round(acc * 100, 2),
            "train_time_s": round(elapsed, 2),
            "y_true":      y_true_all,
            "y_pred":      y_pred_all,
        }
        print(f"    ✅  {model_name}: {acc*100:.2f}%  |  {elapsed:.1f}s")

    return task_results


# ── Prepare arrays (same as Cell 5 in notebook) ──────────────────────────────
feat_cols  = [str(i) for i in range(200)]
X_raw      = np.array(df_label[feat_cols].values, dtype=np.float64)
y_shape    = np.array([l.split('_', 1)[1] if '_' in l else l
                       for l in df_label['Label']])
y_material = np.array(df_label['Material'].values)
y_size     = np.array(df_size['Size'].values)
X_raw_sz   = np.array(df_size[feat_cols].values, dtype=np.float64)


# ── Run comparison ────────────────────────────────────────────────────────────
comparison_results = {
    "Material": run_comparison_loocv(X_raw,    y_material, "MATERIAL"),
    "Shape":    run_comparison_loocv(X_raw,    y_shape,    "SHAPE"),
    "Size":     run_comparison_loocv(X_raw_sz, y_size,     "SIZE"),
}

# ── Save JSON to Drive ────────────────────────────────────────────────────────
results_path = os.path.join(SAVE_PATH, 'comparison_results.json')
with open(results_path, 'w') as f:
    json.dump(comparison_results, f, indent=2)
print(f"\n✅ Saved: {results_path}")

# ── Summary table ─────────────────────────────────────────────────────────────
print("\n" + "="*65)
print(f"{'MODEL':<22} {'MATERIAL':>12} {'SHAPE':>12} {'SIZE':>12}")
print("="*65)
for name in MODEL_NAMES:
    m = comparison_results["Material"][name]["accuracy"]
    s = comparison_results["Shape"][name]["accuracy"]
    z = comparison_results["Size"][name]["accuracy"]
    avg = (m + s + z) / 3
    print(f"{name:<22} {m:>11.2f}% {s:>11.2f}% {z:>11.2f}%  avg={avg:.1f}%")
print("="*65)
