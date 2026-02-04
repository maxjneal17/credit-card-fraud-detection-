import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import gridspec
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef, confusion_matrix, average_precision_score
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import cross_val_score

#Load the dataset
data = pd.read_csv('creditcard.csv')

#Data Preprocessing
fraud = data[data['Class'] == 1]
valid = data[data['Class'] == 0]

# Calculate the ratio of fraud to valid transactions
fraudtovalid = len(fraud)/float(len(valid))


# Feature Engineering: Create a new feature 'Hour' from 'Time', and log-transform 'Amount'
data['Hour'] = (data['Time']/3600) % 24
data['Amount_log'] = np.log1p(data['Amount'])

#Prepare the data for modeling
X = data.drop(['Class', 'Time'], axis = 1)
Y = data['Class']


# Scale the features
scale = StandardScaler()
X_scaled = scale.fit_transform(X)


# Split the dataset into training and testing sets with stratification
xTrain, xTest, yTrain, yTest = train_test_split(X_scaled, Y, test_size=.2, random_state = 42, stratify=Y)

# Handle class imbalance using SMOTE
smote = SMOTE(random_state=42)
X_train_balanced, Y_train_balanced = smote.fit_resample(xTrain, yTrain)


#Model Training and Evaluation
rfc = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1) #Using 200 trees for better performance
rfc.fit(X_train_balanced, Y_train_balanced)
yPred = rfc.predict(xTest)
ypred_proba = rfc.predict_proba(xTest)[:, 1]


# Calculate evaluation metrics
accuracy = accuracy_score(yTest, yPred)
precision = precision_score(yTest, yPred)
recall = recall_score(yTest, yPred)
f1 = f1_score(yTest, yPred)
mcc = matthews_corrcoef(yTest, yPred)
pr_auc = average_precision_score(yTest, ypred_proba)


# Print evaluation metrics
print('Model Evaluation: ')
print(f"Accuracy Score: {accuracy:.4f}")
print(f"Average Precision Score: {pr_auc:.4f}")
print(f"Precision Score: {precision:.4f}")
print(f"Recall Score: {recall:.4f}")
print(f"f1 score: {f1:.4f}")
print(f"Matthews Correlation Coefficient: {mcc:.4f}")

#Confusion Matrix Visualization
cm = confusion_matrix(yTest, yPred)
tn, fp, fn, tp = cm.ravel()
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Valid', 'Fraud'], yticklabels=['Valid', 'Fraud'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('True Label') 

print(f"True Negatives: {tn}, False Positives: {fp}, False Negatives: {fn}, True Positives: {tp}")
print(f"Fraud Detection Rate: {tp / (tp + fn)*100:.2f}%")
print(f"False Alarm Rate: {fp / (fp + tn)*100:.2f}%")

# Cross-Validation
cv_f1 = cross_val_score(rfc, X_scaled, Y, cv=5, scoring='f1')
cv_recall = cross_val_score(rfc, X_scaled, Y, cv=5, scoring='recall')
cv_precision = cross_val_score(rfc, X_scaled, Y, cv=5, scoring='precision')

print("Cross-Validation Results:")
print(f"F1 Score: {cv_f1.mean():.4f} ± {cv_f1.std():.4f}")
print(f"Recall Score: {cv_recall.mean():.4f} ± {cv_recall.std():.4f}")
print(f"Precision Score: {cv_precision.mean():.4f} ± {cv_precision.std():.4f}")
print(f"Individual Fold F1 Scores: {cv_f1.round(4)}")

plt.show()