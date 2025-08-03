import pandas as pd
from sklearn import svm 
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

hdisease_data = pd.read_csv('heart.csv')
print(hdisease_data.info())
print(hdisease_data.columns)

y = hdisease_data['target']
x = hdisease_data[['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach',       
       'exang', 'oldpeak', 'slope', 'ca', 'thal']]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 50)

model = svm.SVC(kernel = 'linear').fit(x_train, y_train)
model_2 = svm.SVC(kernel = 'rbf').fit(x_train, y_train)

y_predict = model.predict(x_test)
y_predict2 = model_2.predict(x_test)

matrix_1 = confusion_matrix(y_test, y_predict)
sns.heatmap(matrix_1, annot = True, fmt = 'd')

plt.title('Confusion Matrix 1')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

matrix_2 = confusion_matrix(y_test, y_predict2)
sns.heatmap(matrix_2, annot = True, fmt = 'd')

plt.title('Confusion Matrix 2')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

print(metrics.accuracy_score(y_test, y_predict))
print(metrics.accuracy_score(y_test, y_predict2))