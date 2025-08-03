import pandas as pd
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn import metrics
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt


cancer_data1 = datasets.load_breast_cancer()
print(cancer_data1.keys())
cancer_data = pd.DataFrame(cancer_data1.data)
cancer_data.columns = cancer_data1.feature_names
cancer_data['target'] = cancer_data1.target
#print(cancer_data.columns)

y = cancer_data['target']
x = cancer_data[['mean radius', 'mean texture', 'mean perimeter', 'mean area',
       'mean smoothness', 'mean compactness', 'mean concavity',
       'mean concave points', 'mean symmetry', 'mean fractal dimension',
       'radius error', 'texture error', 'perimeter error', 'area error',
       'smoothness error', 'compactness error', 'concavity error',
       'concave points error', 'symmetry error', 'fractal dimension error',
       'worst radius', 'worst texture', 'worst perimeter', 'worst area',
       'worst smoothness', 'worst compactness', 'worst concavity',
       'worst concave points', 'worst symmetry', 'worst fractal dimension'
       ]]

print(cancer_data.info())
print(cancer_data.head())

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.4, random_state = 40)

# can also use kernel = 'rbf' for complex structures
model = svm.SVC( kernel = 'linear').fit(x_train, y_train)

y_predict = model.predict(x_test)

matrix = confusion_matrix(y_test, y_predict)
sns.heatmap(matrix, annot = True, fmt = 'd')

plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

print(metrics.accuracy_score(y_test, y_predict))