import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV 


# Load cleaned dataset
df = pd.read_csv("cleaned_dataset/cleaned_stock_prices_data_set.csv")


# Create classification target
# 1 = price went up, 0 = price went down or stayed the same
df['price_up'] = (df['close'] > df['open']).astype(int)

# Features (input variables)
X = df[['open', 'high', 'low', 'volume']]

# Target (what we want to predict)
y = df['price_up']

# Initialize the scaler
scaler = StandardScaler()

# Fit and transform the features
X_scaled = scaler.fit_transform(X)

#split the data into training and testing sets with 80% training and 20% testing size
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

#create a logisticRegression model have we have a benchmark for other model to be used  
#with this model we 
log_reg = LogisticRegression(
    random_state=42
    )

#train the model
log_reg.fit(X_train, y_train)

#predict 
y_pred = log_reg.predict(X_test)

# Evaluate the result using accuracy 
accuracy = accuracy_score(y_test, y_pred)
print("Logistic Regression Accuracy:", accuracy)

#full evaluation metric
print(classification_report(y_test, y_pred))

# Creating Decision Tree Classifier model
dt_model = DecisionTreeClassifier(
    random_state=42
    )

# Train the Decision Tree model
dt_model.fit(X_train, y_train)

# Predict using the Decision Tree model
y_pred_dt = dt_model.predict(X_test)

# Evaluate Decision Tree model Acurracy
dt_accuracy = accuracy_score(y_test, y_pred_dt)
print("Decision Tree Accuracy:", dt_accuracy)

print(classification_report(y_test, y_pred_dt))


# Create Random Forest model
rf_model = RandomForestClassifier(
    n_estimators=1000,      # number of trees
    random_state=42,
    n_jobs=-1              # use all CPU cores
)

# Train the model
rf_model.fit(X_train, y_train)

# Make predictions
y_pred_rf = rf_model.predict(X_test)

# Evaluate performance
accuracy = accuracy_score(y_test, y_pred_rf)
print("Random Forest Accuracy:", accuracy)

print(classification_report(y_test, y_pred_rf))

# Parameter grid
param_grid = {
    'C': [0.01, 0.1, 1, 10],
    'solver': ['lbfgs'],
    'class_weight': [None, 'balanced']
}

# Grid search
grid_search = GridSearchCV(
    log_reg,
    param_grid,
    cv=3,
    scoring='f1',
    n_jobs=-1,
    verbose=1
)

# Fit
grid_search.fit(X_train, y_train)

# Best model
best_logreg = grid_search.best_estimator_

# Predictions
y_pred = best_logreg.predict(X_test)

# Evaluation
print("Best Parameters:", grid_search.best_params_)
print("Tuned Logistic Regression Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
