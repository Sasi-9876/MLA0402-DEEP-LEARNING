from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

actual = [1, 0, 1, 1, 0, 1, 0, 0]
predicted = [1, 0, 1, 0, 0, 1, 1, 0]

print("Confusion Matrix:\n", confusion_matrix(actual, predicted))
print("Accuracy:", accuracy_score(actual, predicted))
print(classification_report(actual, predicted))