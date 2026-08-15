# Day 9 - Smart Expense Categorization POC

## Deliverables
- AI feature specification: feature_specification.md
- Architecture diagram: architecture_diagram.md
- Working POC API: expense_categorization_api.py
- API experiment payload: sample_expense_request.json
- Postman collection: postman_collection.json
- PowerShell test script: test_api.ps1

## Chosen Technology (Short Explanation)
This POC uses a hybrid approach: lightweight keyword hints + Scikit-learn Pipeline with Logistic Regression.

Why this choice:
- Fast to train and serve
- Lightweight for early-stage deployment
- Better early precision on common shopkeeper expense phrases
- Good baseline for mixed text + numeric inputs
- Easy to upgrade later to LightGBM or multilingual BERT

## Run Instructions
1. Install dependencies
```bash
pip install -r requirements.txt
```

2. Start API
```bash
uvicorn expense_categorization_api:app --reload --port 8002
```

3. Test API endpoint
```bash
curl -X POST "http://127.0.0.1:8002/categorize" -H "Content-Type: application/json" -d "{\"note\":\"Paid monthly electricity bill\",\"amount\":9800,\"payment_mode\":\"bank\"}"
```

## API Endpoints
- GET /
- GET /model-info
- POST /categorize

## Postman Testing
1. Import postman_collection.json.
2. Keep base_url as http://127.0.0.1:8002.
3. Run Health Check, Model Info, and Categorize Expense requests.

## PowerShell Testing
Run this from the Day 9 folder:
```powershell
./test_api.ps1
```

## Example Output
```json
{
  "predicted_category": "Utilities",
  "confidence": 0.95,
  "top_suggestions": [
    {"category": "Utilities", "confidence": 0.95},
    {"category": "Review", "confidence": 0.03},
    {"category": "Manual Override", "confidence": 0.02}
  ]
}
```

## Integration Targets
- Website: demonstration form and public feature preview
- Web Application: production expense-entry autofill
- Mobile Application: real-time category suggestion before save
