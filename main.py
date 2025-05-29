import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.ensemble import StackingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
import xgboost as xgb
import lightgbm as lgb

try:
    train_df = pd.read_csv('train.csv')
    test_df = pd.read_csv('test.csv')
except FileNotFoundError:
    print("Make sure 'train.csv' and 'test.csv' are in the same directory.")
    exit()

train_df['combined_text'] = train_df['title'].fillna('') + " " + train_df['text'].fillna('')
test_df['combined_text'] = test_df['title'].fillna('') + " " + test_df['text'].fillna('')

X_train = train_df['combined_text']
y_train_hazard = train_df['hazard-type']
y_train_product = train_df['product-category']
X_test = test_df['combined_text']

tfidf_vectorizer = TfidfVectorizer(max_features=5000)

X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)

y_train_hazard_encoded, hazard_labels = pd.factorize(y_train_hazard)
y_train_product_encoded, product_labels = pd.factorize(y_train_product)

estimators_hazard_advanced = [
    ('lr', LogisticRegression(max_iter=1000, solver='liblinear')),
    ('dt', DecisionTreeClassifier(random_state=42)),
    ('rf', RandomForestClassifier(n_estimators=200, random_state=42)),
    ('svm', SVC(kernel='linear', probability=True, random_state=42)),
    ('nb', MultinomialNB()),
    ('xgb', xgb.XGBClassifier(objective='multi:softmax', num_class=y_train_hazard.nunique(), use_label_encoder=False, eval_metric='mlogloss', n_estimators=200)), 
    ('lgb', lgb.LGBMClassifier(objective='multiclass', num_class=y_train_hazard.nunique(), random_state=42, n_estimators=200)) 
]

meta_model_hazard = LogisticRegression(max_iter=1000, solver='liblinear')

stk_hazard_advanced = StackingClassifier(estimators=estimators_hazard_advanced, final_estimator=meta_model_hazard, cv=5)

print("\nTraining Advanced Stacking Model for Hazard Type...")
stk_hazard_advanced.fit(X_train_tfidf, y_train_hazard_encoded)
predictions_hazard_stk_advanced_encoded = stk_hazard_advanced.predict(X_test_tfidf)
predictions_hazard_stk_advanced = [hazard_labels[i] for i in predictions_hazard_stk_advanced_encoded]

estimators_product_advanced = [
    ('lr', LogisticRegression(max_iter=1000, solver='liblinear')),
    ('dt', DecisionTreeClassifier(random_state=42)),
    ('rf', RandomForestClassifier(n_estimators=200, random_state=42)),
    ('svm', SVC(kernel='linear', probability=True, random_state=42)),
    ('nb', MultinomialNB()),
    ('xgb', xgb.XGBClassifier(objective='multi:softmax', num_class=y_train_product.nunique(), use_label_encoder=False, eval_metric='mlogloss', n_estimators=200)), 
    ('lgb', lgb.LGBMClassifier(objective='multiclass', num_class=y_train_product.nunique(), random_state=42, n_estimators=200)) 
]

meta_model_product = LogisticRegression(max_iter=1000, solver='liblinear')

stk_product_advanced = StackingClassifier(estimators=estimators_product_advanced, final_estimator=meta_model_product, cv=5) 

print("Training Advanced Stacking Model for Product Category...")
stk_product_advanced.fit(X_train_tfidf, y_train_product_encoded)
predictions_product_stk_advanced_encoded = stk_product_advanced.predict(X_test_tfidf)
predictions_product_stk_advanced = [product_labels[i] for i in predictions_product_stk_advanced_encoded]

output_df_stk_advanced = pd.DataFrame({
    'ID': test_df['ID'],
    'hazard': predictions_hazard_stk_advanced
})

output_df_stk_advanced.to_csv('output_stk_advanced.csv', index=False)

print("\nAdvanced Stacking Predictions saved to 'output_stk_advanced.csv'")

print("\nEvaluation on Training Data (Metrics for Hazard Type with Advanced Stacking):")
print(classification_report(y_train_hazard_encoded, stk_hazard_advanced.predict(X_train_tfidf), zero_division=0, target_names=hazard_labels))
print("Accuracy for Hazard Type with Advanced Stacking:", accuracy_score(y_train_hazard_encoded, stk_hazard_advanced.predict(X_train_tfidf)))

print("\nEvaluation on Training Data (Metrics for Product Category with Advanced Stacking):")
print(classification_report(y_train_product_encoded, stk_product_advanced.predict(X_train_tfidf), zero_division=0, target_names=product_labels))
print("Accuracy for Product Category with Advanced Stacking:", accuracy_score(y_train_product_encoded, stk_product_advanced.predict(X_train_tfidf)))
