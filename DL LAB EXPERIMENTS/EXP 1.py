from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.metrics import classification_report

actual = [1, 0, 1, 1, 0, 1, 0, 0]
predicted = [1, 0, 1, 0, 0, 1, 1, 0]

cm = confusion_matrix(actual, predicted)

print("Confusion Matrix:\n", cm)
print("Accuracy:", accuracy_score(actual, predicted))
print(classification_report(actual, predicted))
