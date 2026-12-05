"""Why the combined model is really two models: the symptoms alone reveal which dataset a case came from.
Run from the project folder:  python tools/source_check.py"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); os.environ["VETGUARD_DATA"] = "combined"
import ml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
X, lab, grp, srcs = ml.load_real(); names = sorted(set(lab)); y = np.array([names.index(l) for l in lab])
cv = StratifiedGroupKFold(5, shuffle=True, random_state=1)
p = cross_val_predict(ml.candidates(True)["Bernoulli Naive Bayes"], X, y, cv=cv, groups=grp, method="predict_proba").argmax(1)
ideal = {"Coccidiosis", "Gastrointestinal worm infection", "Theileriosis"}
isI = np.array([n in ideal for n in np.array(names)[y]]); predI = np.array([names[k] in ideal for k in p])
print("real (IDEAL) cases predicted as a Kaggle disease: %.0f%%" % (100 * np.mean(~predI[isI])))
print("Kaggle cases predicted as an IDEAL disease:      %.0f%%" % (100 * np.mean(predI[~isI])))
ys = (srcs == "ideal").astype(int)
ps = cross_val_predict(RandomForestClassifier(200, random_state=0), X, ys, cv=cv, groups=grp, method="predict_proba")[:, 1]
print("AUC for telling IDEAL from Kaggle using the symptoms alone: %.3f (1.0 = perfectly)" % roc_auc_score(ys, ps))
print("signs per case: IDEAL %.1f, Kaggle %.1f" % (X[srcs == "ideal"].sum(1).mean(), X[srcs == "kaggle"].sum(1).mean()))
