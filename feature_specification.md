# Day 9 - AI Feature Specification

## Selected Primary Feature
Smart Expense Categorization

Why selected:
- High-frequency user action in ledger and expense tracking
- Immediate reduction in manual work and data-entry inconsistency
- Strong fit for offline-first and multilingual HisabDo usage

## Problem Statement
HisabDo users repeatedly enter expense notes and manually choose categories. This creates friction, slows bookkeeping, and causes inconsistent tagging that weakens reports and insights.

## Complete Workflow
1. User creates an expense entry from Website, Web App, or Mobile App.
2. App sends note, amount, and payment mode to categorization API.
3. API preprocesses text and numeric features.
4. Trained model predicts category probabilities.
5. API returns best category with confidence and top suggestions.
6. UI auto-fills category but lets user confirm/edit.
7. Final user-confirmed category is saved as feedback for model improvement.

## Feature IO Mapping
### Input
- Expense note text
- Amount
- Payment mode
- Optional metadata: language, merchant, timestamp

### Processing
- Text normalization (lowercase, trim)
- Keyword hint matching for high-confidence common business terms
- TF-IDF feature extraction from note text
- Numeric scaling for amount
- One-hot encoding for payment mode
- Multi-class classification and confidence scoring

### AI/ML Model or API
POC model:
- Hybrid rule + ML approach
- Rule hints for frequent terms (for example electricity, fuel, rent)
- Logistic Regression with Scikit-learn Pipeline + ColumnTransformer

Production candidates:
- LightGBM/XGBoost (hybrid tabular + text vectors)
- DistilBERT multilingual classifier (when higher recall needed)

### Output
- Predicted category
- Confidence score
- Top 3 category suggestions

## Model/API Research Summary
1. Logistic Regression (chosen for POC)
- Pros: fast, light, explainable baseline, easy deployment
- Cons: limited semantic understanding for complex text

2. LightGBM/XGBoost + text embeddings
- Pros: strong performance on mixed numeric/text features
- Cons: feature engineering overhead

3. Multilingual DistilBERT/BERT-mini
- Pros: better semantic handling for Urdu/Hindi/English mix
- Cons: larger latency and infrastructure cost

4. External API fallback
- OpenAI or Gemini classification prompts for low-confidence cases
- Useful for cold-start categories before retraining

## Integration Plan
### Website
- Add category suggestion in online demo form and docs examples.
- Show confidence chips and explainability tooltip.

### Web Application
- Integrate API call in expense entry form.
- Provide one-click accept suggestion and manual override.
- Log user corrections for retraining dataset.

### Mobile Application
- Trigger prediction after user types note or amount.
- Suggest category in real time with minimal latency.
- Cache lightweight model predictions for offline queue sync.

## Non-Functional Requirements
- API response target: under 300 ms for single request
- Confidence threshold for auto-apply: for example 0.70
- Full audit logging for prediction and user correction
- Privacy-safe storage and secure transmission
