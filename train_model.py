import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# 1. Load Data
data = pd.read_csv('data/heart.csv')

# 2. Split Features and Target
X = data.drop('target', axis=1)
y = data['target']

# 3. Split into Training and Testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Train Model
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# 5. Save the model to the 'models' folder
joblib.dump(model, 'models/heart_model.pkl')
print("Model trained and saved successfully!")