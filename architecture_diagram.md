# Day 9 - Architecture Diagram (Primary Feature)

## Smart Expense Categorization

```mermaid
flowchart LR
    U[User] --> A[HisabDo App Layer]
    A --> I[Integration Layer: Expense API Client]
    I --> S[AI Service: Categorization Endpoint]
    S --> P[Preprocessing Pipeline\nTF-IDF + Amount Scaling + Payment Mode Encoding]
    P --> M[ML Model\nMultinomial Logistic Regression]
    M --> R[Response Builder\nCategory + Confidence + Top 3 Suggestions]
    R --> A
    A --> U2[User Confirms or Edits Category]
    U2 --> F[Feedback Store for Retraining]

    subgraph Channels
    W[Website]
    WB[Web Application]
    MB[Mobile Application]
    end

    W --> A
    WB --> A
    MB --> A
```

## Request-Response Path
User -> Application -> AI Service -> Model/API -> Response
