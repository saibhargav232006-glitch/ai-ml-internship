
from sklearn.datasets import load_iris          
from sklearn.model_selection import train_test_split  
from sklearn.linear_model import LogisticRegression   
from sklearn.metrics import accuracy_score, classification_report  


iris = load_iris()

X = iris.data    
y = iris.target  
print("Dataset loaded!")
print(f"Total flowers in dataset: {len(X)}")
print(f"Features for each flower: {X.shape[1]}")
print(f"Flower types: {iris.target_names}")
print()


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training flowers: {len(X_train)}")  
print(f"Testing flowers: {len(X_test)}")    
print()


model = LogisticRegression(max_iter=200)

model.fit(X_train, y_train)

print("Model training complete!")
print()


predictions = model.predict(X_test)

print("Sample predictions vs actual:")
for i in range(5):
    predicted_flower = iris.target_names[predictions[i]]
    actual_flower = iris.target_names[y_test[i]]
    correct = "✓" if predictions[i] == y_test[i] else "✗"
    print(f"  Predicted: {predicted_flower} | Actual: {actual_flower} {correct}")
print()


accuracy = accuracy_score(y_test, predictions)
print(f"Model Accuracy: {accuracy * 100:.2f}%")
print()

print("Detailed Report:")
print(classification_report(y_test, predictions,
      target_names=iris.target_names))